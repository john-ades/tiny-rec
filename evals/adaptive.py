"""Cold-start checks for adaptive feeds. Independent of the VW lifecycle tests."""

import json
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tiny_rec import engine, feed, ranking, routing, store, vectors

from .hybrid import inputs
from .metrics import ranking as relevance


def cases(fixture, split):
    start = 8 if split == "test" else 0
    names = {doc: q for q, doc in fixture["semantic"]}
    for kind in ("semantic", "multi", "exact"):
        for case in fixture[kind][start : start + 8]:
            if kind == "multi":
                a, b, c = case
                yield (
                    kind,
                    [(names[a], 1), (names[b], 0.8), (names[c], -1)],
                    {a: 3, b: 2},
                )
            else:
                query, doc = case
                yield kind, [(query, 1)], {doc: 3}


def run(split):
    fixture = json.loads(Path(__file__).with_suffix(".json").read_text())
    catalog = fixture["documents"]
    examples = list(cases(fixture, split))
    texts = sorted({text for _, refs, _ in examples for text, _ in refs})
    model, parts, encoded = inputs(catalog, texts)
    lookup = {
        text: vectors.parse([p for p in row if p.get("indices", True)])
        for text, row in zip(texts, encoded, strict=True)
    }
    with TemporaryDirectory() as td:
        path = Path(td) / "test.sqlite"
        store.initialize(path)
        with closing(store.connect(path)) as db:
            service = engine.Engine()
            engine.write_policy(db, "test", "home", {"revision": 1, "actions": {}})
            for doc, data in zip(catalog, parts, strict=True):
                service.document(
                    db, "test", doc, 1, {"visibility": "public", "parts": data}
                )
            snapshot = service.catalog(db, "test")
            docs = snapshot.public_docs
            config, _ = routing.resolve(
                db,
                "test",
                "home",
                {},
                feed.Settings(),
                lookup[texts[0]],
                docs,
                snapshot.spaces,
            )
    methods = {
        "default": config,
        "dense": feed.Settings(space_weights={"dense": 1}),
        "sparse": feed.Settings(space_weights={"terms": 1}),
        "maxsim": feed.Settings(space_weights={"phrases": 1}),
        "equal": feed.Settings(),
        "weighted": feed.Settings(space_weights={"dense": 2, "terms": 1, "phrases": 1}),
    }
    groups = {name: feed.clusters(docs, opt) for name, opt in methods.items()}

    def draw(name, queries, seed, control="greedy"):
        opts = methods[name]
        refs = defaultdict(list)
        interests = {}
        for text, weight in queries:
            for space, block in lookup[text].items():
                if opts.space_weights and space not in opts.space_weights:
                    continue
                refs[space].append((block.rows[0], weight))
                if weight > 0:
                    interests[text + space] = (weight, {space: vectors.center(block)})
        selection = feed.Selection(groups[name], opts, interests, control=control)
        items, audit = ranking.rank(
            docs,
            refs,
            [],
            {},
            {},
            5,
            seed,
            decision=selection,
            indexes=snapshot.indexes,
        )
        return [item["document_id"] for item in items], audit

    details: list[dict] = []
    for i, (kind, queries, labels) in enumerate(examples):
        grades = dict.fromkeys(catalog, 0) | labels
        rrf = defaultdict(float)
        orders = {}
        for name in methods:
            ids, audit = draw(name, queries, i)
            orders[name] = ids
            if name in ("dense", "sparse", "maxsim"):
                for n, card in enumerate(audit["candidates"], 1):
                    if card["prior"] > 0:
                        rrf[card["document_id"]] += 1 / (60 + n)
        orders["rrf"] = sorted(rrf, key=rrf.__getitem__, reverse=True)[:5]
        orders["random"] = draw("default", [], i, "random")[0]
        orders["empty"] = draw("default", [], i)[0]
        rotated = examples[(i + 1) % len(examples)][1]
        orders["shuffled"] = draw("default", rotated, i)[0]
        metrics = {
            name: relevance(ids, grades, 5)["ndcg"] for name, ids in orders.items()
        }
        parity = orders["default"] == orders["dense"]
        sampled = defaultdict(list)
        fill = []
        for seed in range(30):
            reference = None
            for name in ("default", "dense", "equal", "weighted", "empty", "shuffled"):
                refs = (
                    []
                    if name == "empty"
                    else rotated
                    if name == "shuffled"
                    else queries
                )
                ids, _ = draw(name if name in methods else "default", refs, seed, None)
                if name == "default":
                    reference = ids
                    fill.append(len(ids) / 5)
                if name == "dense":
                    parity &= reference == ids
                sampled[name].append(relevance(ids, grades, 5)["ndcg"])
        metrics.update({"feed_" + k: float(np.mean(v)) for k, v in sampled.items()})
        details.append(
            {
                "category": kind,
                "queries": queries,
                "orders": orders,
                "ndcg": metrics,
                "parity": parity,
                "fill": min(fill),
            }
        )

    def means(rows):
        return {
            name: float(np.mean([r["ndcg"][name] for r in rows]))
            for name in rows[0]["ndcg"]
        }

    overall = means(details)
    categories = {}
    rng = np.random.default_rng(17)
    for kind in ("semantic", "multi", "exact"):
        rows = [r for r in details if r["category"] == kind]
        delta = [r["ndcg"]["feed_default"] - r["ndcg"]["feed_equal"] for r in rows]
        ci = np.quantile(
            rng.choice(delta, (1000, len(rows))).mean(axis=1), [0.025, 0.975]
        )
        categories[kind] = {"ndcg": means(rows), "delta_vs_equal_95": ci.tolist()}
    return {
        "model": model,
        "split": split,
        "seeds": 30,
        "cases": len(details),
        "parity": sum(r["parity"] for r in details),
        "min_fill": min(r["fill"] for r in details),
        "gain_empty": overall["feed_default"] - overall["feed_empty"],
        "gain_shuffled": overall["feed_default"] - overall["feed_shuffled"],
        "ndcg": overall,
        "categories": categories,
        "details": details,
    }
