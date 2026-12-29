"""Deterministic multi-hop retrieval and VW checks with authored relevance labels."""

import math
import random
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from tiny_rec import engine, feed, ranking, retrieval, signals, store

from .metrics import ranking as relevance
from .signals import _predict

SPACE = "relations-v1"
K = 5
DRAWS = 20
GROUPS = 9  # One development group, eight held-out groups.
WEIGHTS = {"dense": 1.0, SPACE: 4.0}


@dataclass
class Case:
    task: str
    kind: str
    positive: list[str]
    expected: dict[str, str]  # relevant document -> expected explanation
    negative: tuple[str, ...] = ()
    repelled: tuple[str, ...] = ()


def _fixture(core, db):
    basis = np.eye(32).tolist()
    docs = []
    edges = []
    cases = []

    def publish(key, kind, axis):
        docs.append(key)
        parts = [
            {"name": "topic", "space_id": "dense", "vector": basis[axis]},
            {"name": "links", "type": "graph", "space_id": SPACE, "edges": []},
        ]
        core.document(
            db,
            "fixture",
            key,
            1,
            {
                "visibility": "public",
                "metadata": {"kind": kind, "cluster": key},
                "parts": parts,
            },
            now=1,
        )
        return key

    def link(src, *dst, relation, weight=1.0, reverse=0.0):
        edges.append(
            {
                "source_id": src,
                "relation": relation,
                "targets": list(dst),
                "revision": 1,
                "weight": weight,
                "reverse_weight": reverse,
            }
        )

    for i in range(GROUPS):
        # The true matches are orthogonal to the source. Another group's
        # documents match its dense topic exactly.
        axis = (i + 1) % GROUPS
        movies = [publish(f"seed:{i}:{j}", "seed", i) for j in range(10)]
        cast = [publish(f"film:{i}:{j}", "movie", axis) for j in range(K)]
        tags = [publish(f"tag:{i}:{j}", "tag", axis) for j in range(K)]
        first = publish(f"first:{i}", "seed", i)
        tracks = [publish(f"track:{i}:{j}", "track", axis) for j in range(K)]
        posts = [publish(f"post:{i}:{j}", "post", axis) for j in range(K)]
        actor, direct, bridge = f"actor:{i}", f"topic:{i}", f"cooccurs:{i}"
        album, artist, sibling = f"album:{i}", f"artist:{i}", f"sibling:{i}"
        creator, peer = f"creator:{i}", f"peer:{i}"
        genre, bad = f"genre:{i}", f"villain:{i}"
        disliked = tuple(f"film:{axis}:{j}" for j in range(K))
        for movie in movies:
            link(movie, direct, relation="tagged")
        for movie in movies[:2]:
            link(movie, actor, relation="stars")
        link(actor, *cast, relation="appears_in")
        link(direct, bridge, relation="describes")
        link(bridge, *tags, relation="tagged")
        link(first, album, relation="on_album")
        link(album, artist, relation="performed_by")
        link(artist, sibling, relation="recorded")
        link(sibling, *tracks, relation="includes")
        link(creator, posts[0], relation="authored")
        link(creator, peer, relation="endorses")
        link(peer, *posts[1:], relation="authored")
        for movie in movies[2:6]:
            link(movie, genre, relation="genre")
        link(genre, *cast, relation="includes")
        link(movies[5], bad, relation="stars", weight=3)
        link(bad, *disliked, relation="appears_in")
        cases.extend(
            [
                Case("cast_bridge", "movie", movies[:2], dict.fromkeys(cast, actor)),
                Case("emergent_tags", "tag", movies, dict.fromkeys(tags, direct)),
                Case("deep_hierarchy", "track", [first], dict.fromkeys(tracks, album)),
                Case(
                    "social_antispam",
                    "post",
                    [creator],
                    {posts[0]: creator, **dict.fromkeys(posts[1:], peer)},
                ),
                Case(
                    "signed_collateral",
                    "movie",
                    movies[2:5],
                    dict.fromkeys(cast, genre),
                    (movies[5],),
                    disliked,
                ),
            ]
        )
    for j in range(40):
        spam = publish(f"spam:{j}", "post", 31)
        link(f"bot:{j}", spam, relation="authored")
        link(f"bot:{j}", *(f"creator:{i}" for i in range(GROUPS)), relation="follows")
    # Weighted out-degree 3000. Residual arriving at the hub cannot clear ε.
    link("genre:broad", *docs[:300], relation="includes", weight=10, reverse=0.1)
    core.edges(db, "fixture", {"space_id": SPACE, "edges": edges})
    return cases


def _score(catalog, case):
    docs = catalog.select(catalog.public, set(), {"kind": case.kind})
    ids = [d["id"] for d in docs]
    refs = defaultdict(list)
    direct = defaultdict(float)
    graph = catalog.graphs[SPACE]
    for key in [*case.positive, *case.negative]:
        weight = -1 if key in case.negative else 1
        refs[SPACE].append((("vertex", key), weight))
        if key in catalog.docs:
            refs["dense"].append((catalog.docs[key]["center"]["dense"], weight))
        if weight > 0:
            targets, weights = graph.neighbors(graph.vertex(key))
            degree = float(weights.sum())
            for code, value in zip(targets, weights, strict=True):
                direct[graph.identifier(int(code))] += float(value) / degree
    options = feed.Settings(space_weights=WEIGHTS, diverse=False, exploration=0)
    scores, _, channels = retrieval.rank_scores(
        docs,
        refs,
        catalog.indexes,
        options,
        64,
        np.arange(len(ids)),
        np.zeros(len(ids)),
        None,
    )
    evidence = retrieval.evidence(range(len(ids)), channels)
    examples = [
        signals.Example(
            case.task,
            [],
            {"prior": float(scores[i]), "signals": evidence[i]},
            int(key in case.expected),
        )
        for i, key in enumerate(ids)
    ]
    items, _ = ranking.rank(
        docs,
        refs,
        [],
        {},
        {},
        K,
        0,
        indexes=catalog.indexes,
        decision=feed.Selection({key: key for key in ids}, options, control="greedy"),
    )
    methods = {
        "hybrid_graph": scores,
        "graph_only": channels[SPACE].score,
        "dense_only": channels["dense"].score
        if "dense" in channels
        else np.zeros(len(ids)),
        "one_hop": np.array([direct[key] for key in ids]),
        "random": np.zeros(len(ids)),
    }
    return ids, items, examples, methods


def _sample(ids, scores, seed, *, direct=False):
    """Use serving's plausible mask and epsilon draw, holding the scored pool fixed."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    pool = [{"prior": x} for x in scores]
    available = [int(i) for i in order if not direct or scores[i] > 0]
    chosen = []
    while available and len(chosen) < K:
        mask = feed._plausible_mask(pool, available, scores)
        i, _, _ = ranking._epsilon_draw(pool, mask, rng)
        available.remove(i)
        chosen.append(ids[i])
    return chosen


def run():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "fixture.sqlite"
        store.initialize(path)
        core = engine.Engine()
        with closing(store.connect(path)) as db, db:
            cases = _fixture(core, db)
            catalog = core.catalog(db, "fixture")

    train = [row for case in cases[:5] for row in _score(catalog, case)[2]]
    test = cases[5:]
    scored = [_score(catalog, case) for case in test]
    rows = [row for _, _, examples, _ in scored for row in examples]
    shuffled = [row.label for row in train]
    random.Random(31).shuffle(shuffled)
    control = [replace(row, label=y) for row, y in zip(train, shuffled, strict=True)]
    probabilities = {
        name: _predict(data, rows, WEIGHTS)
        for name, data in (("vw_signals", train), ("shuffled", control))
    }
    results = defaultdict(list)
    tasks = defaultdict(list)
    explanations = []
    spam, spam_hits, hub_hits, repelled = [], [], [], []
    start = 0
    for i, (case, (ids, items, _, methods)) in enumerate(
        zip(test, scored, strict=True)
    ):
        grades = {key: int(key in case.expected) for key in ids}
        for name, probs in probabilities.items():
            methods[name] = np.asarray(probs[start : start + len(ids)])
        start += len(ids)
        for name, values in methods.items():
            # Use the actual serving order for the hybrid, randomize ties
            # identically across the controls, and abstain on absent direct links.
            if name == "hybrid_graph":
                order = [item["document_id"] for item in items]
            else:
                perm = np.random.default_rng(i).permutation(len(ids))
                order = [
                    ids[j]
                    for j in sorted(perm, key=lambda j: -values[j])
                    if name != "one_hop" or values[j] > 0
                ][:K]
            metrics = relevance(order, grades, K)
            metrics["feed_ndcg"] = mean(
                relevance(
                    _sample(ids, values, seed, direct=name == "one_hop"), grades, K
                )["ndcg"]
                for seed in range(DRAWS)
            )
            results[name].append(metrics)
            if name == "hybrid_graph":
                tasks[case.task].append(metrics)
        for item in items:
            key = item["document_id"]
            explanations.append(
                key in case.expected
                and case.expected[key] == item.get("via_document_id")
            )
        if case.task == "social_antispam":
            spam.extend(item["document_id"].startswith("spam:") for item in items)
            spam_hits.extend(
                bool(score > 0)
                for key, score in zip(ids, methods["graph_only"], strict=True)
                if key.startswith("spam:")
            )
        if case.task == "deep_hierarchy":
            hub_hits.extend(
                bool(score > 0)
                for key, score in zip(ids, methods["graph_only"], strict=True)
                if key not in case.expected
            )
        if case.task == "signed_collateral":
            repelled.extend(
                methods["graph_only"][ids.index(key)] < 0 for key in case.repelled
            )

    def summary(metrics):
        return {
            key: mean(m[key] for m in metrics)
            for key in ("ndcg", "recall", "feed_ndcg")
        }

    methods = {k: summary(v) for k, v in results.items()}
    methods["hybrid_graph"]["via_accuracy"] = mean(explanations)
    for name, probs in probabilities.items():
        methods[name]["log_loss"] = mean(
            -math.log(max(1e-15, p if row.label else 1 - p))
            for row, p in zip(rows, probs, strict=True)
        )
    metrics = {k: summary(v) for k, v in tasks.items()}
    metrics["social_antispam"]["spam_rate"] = mean(spam)
    metrics["social_antispam"]["spam_reached_rate"] = mean(spam_hits)
    metrics["deep_hierarchy"]["unrelated_reached_rate"] = mean(hub_hits)
    metrics["signed_collateral"]["repulsion_rate"] = mean(map(bool, repelled))
    return {
        "description": "Synthetic held-out queries and authored labels. VW uses separate development queries.",
        "documents": len(catalog.docs),
        "hubs": len(catalog.graphs[SPACE].latent_ids),
        "cases": len(test),
        "k": K,
        "draws_per_case": DRAWS,
        "methods": methods,
        "tasks": metrics,
        "gains": {
            "hybrid_minus_dense_ndcg": methods["hybrid_graph"]["ndcg"]
            - methods["dense_only"]["ndcg"],
            "emergent_minus_one_hop_ndcg": metrics["emergent_tags"]["ndcg"]
            - mean(
                m["ndcg"]
                for case, m in zip(test, results["one_hop"], strict=True)
                if case.task == "emergent_tags"
            ),
            "hierarchy_ndcg": metrics["deep_hierarchy"]["ndcg"],
            "social_spam_rate": mean(spam),
            "vw_minus_best_control_ndcg": methods["vw_signals"]["ndcg"]
            - max(methods[key]["ndcg"] for key in ("dense_only", "random", "shuffled")),
        },
    }
