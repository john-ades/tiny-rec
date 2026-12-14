"""Independent, explicitly judged cold-start cases, no simulated feedback."""

from collections import defaultdict
from dataclasses import asdict, replace

from sklearn.feature_extraction.text import TfidfVectorizer

from tiny_rec import feed, ranking

from .metrics import cluster_ndcg, diversity, summarize
from .metrics import ranking as relevance


def run(config):
    from examples.granite_embeddings import GraniteEncoder
    from tiny_rec.vectors import Block

    encoder = GraniteEncoder()
    ids = sorted(config["documents"])
    texts = [config["documents"][i] for i in ids]
    seeds = [j["seed"] for j in config["judgments"]]
    if len(seeds) < 2:
        raise ValueError("supply at least two judged seed profiles")
    vectors = encoder.encode(texts + seeds)
    tfidf = TfidfVectorizer().fit(texts).transform(texts + seeds)
    docs = [
        {
            "id": i,
            "revision": 1,
            "metadata": {},
            "blocks": {"text": Block("dense", [v])},
            "center": {"text": v},
        }
        for i, v in zip(ids, vectors[: len(ids)], strict=True)
    ]
    settings = feed.Settings(**config.get("feed", {}))
    groups = feed.clusters(docs, settings)
    results = defaultdict(list)
    limit = config["limit"]
    sweep = {f"explore_{n}": n / 100 for n in (0, 10, 20, 30, 40)}
    for index, case in enumerate(config["judgments"]):
        if set(case["grades"]) - set(ids):
            raise ValueError("unknown document in case judgments")
        grades = dict.fromkeys(ids, 0)
        grades.update(case["grades"])
        seed = vectors[len(ids) + index]
        shuffled = vectors[len(ids) + (index + 1) % len(seeds)]
        lexical = (tfidf[: len(ids)] @ tfidf[len(ids) + index].T).toarray().ravel()
        for mode in [
            "random",
            "tfidf",
            "nonpersonalized",
            "shuffled",
            "content",
            "unconstrained",
            "full",
            *sweep,
        ]:
            ref = shuffled if mode == "shuffled" else seed
            interests = (
                {}
                if mode in ("random", "nonpersonalized", "tfidf")
                else {"text": [(ref, 1)]}
            )
            options = settings
            if mode in sweep:
                options = replace(settings, exploration=sweep[mode])
            info = {
                "eligible_count": len(docs),
                "options": asdict(options),
                "interest_weights": {"seed": 1} if interests else {},
                "eligible_clusters": len(set(groups.values())),
                "history_complete": True,
            }
            controls: dict[str, feed.Control] = {
                "random": "random",
                "content": "greedy",
                "unconstrained": "unconstrained",
            }
            control = controls.get(mode)
            selection = feed.Selection(
                groups,
                options,
                {"seed": (1, {"text": ref})} if interests else {},
                control=control,
            )
            if mode == "tfidf":
                order = sorted(range(len(ids)), key=lambda i: -lexical[i])[:limit]
                slots = [
                    {
                        "document_id": ids[i],
                        "entropy_bits": 0,
                        "support": "0x1",
                        "intent": "lexical",
                    }
                    for i in order
                ]
                cards = [{"document_id": ids[i]} for i in order]
                ordered_docs = [docs[i] for i in order]
                feed.annotate(cards, ordered_docs, selection)
                feed.record_distances(slots, ordered_docs)
            else:
                _, audit = ranking.rank(
                    docs, interests, [], {}, {}, limit, index, decision=selection
                )
                pool = audit["candidates"]
                slots = audit["slots"]
                cards = [pool[s["action_index"]] for s in slots]
            ordered = [i["document_id"] for i in cards]
            results[mode].append(
                {
                    "case": index,
                    "ids": ordered,
                    "metrics": {
                        **relevance(ordered, grades, limit),
                        "cluster_ndcg": cluster_ndcg(ordered, grades, groups, limit),
                        **diversity(cards, slots, info, limit),
                    },
                }
            )
    for name, field in (
        ("nonpersonalized", "personalization_gain"),
        ("shuffled", "gain_over_shuffled"),
    ):
        for rows in results.values():
            for row, base in zip(rows, results[name], strict=True):
                if base["metrics"]["ndcg"] is not None:
                    row["metrics"][field] = (
                        row["metrics"]["ndcg"] - base["metrics"]["ndcg"]
                    )
    curve = {
        str(fraction): summarize([r["metrics"] for r in results.pop(key)])
        for key, fraction in sweep.items()
    }
    return {
        "exploration_sweep": curve,
        "description": "Author-judged seed cases only. No user feedback or causal inference.",
        "documents": len(ids),
        "cases": len(seeds),
        "k": limit,
        "model": encoder.space_id,
        "methods": {
            k: summarize([r["metrics"] for r in rows]) for k, rows in results.items()
        },
        "details": results,
    }
