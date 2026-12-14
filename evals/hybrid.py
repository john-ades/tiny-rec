"""Held-out query checks for the vector pipeline, with no serving DB or user data."""

import json
from collections import defaultdict
from contextlib import closing
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.feature_extraction.text import TfidfVectorizer

from examples.granite_embeddings import GraniteEncoder
from tiny_rec import engine, feed, ranking, store, vectors

from .metrics import ranking as relevance
from .metrics import summarize


def inputs(documents, queries):
    """Use Granite on whole texts and on short phrases as distinct test spaces."""
    encoder = GraniteEncoder()
    texts = [*documents.values(), *queries]
    lexical = TfidfVectorizer().fit(list(documents.values())).transform(texts)
    phrases = [
        [" ".join(t.split()[i : i + 3]) for i in range(0, len(t.split()), 3)]
        for t in texts
    ]
    words = sorted({p for group in phrases for p in group})
    lookup = dict(zip(words, encoder.encode(words), strict=True))
    rows = []
    for i, v in enumerate(encoder.encode(texts)):
        sparse = lexical[i]
        parts = [
            {
                "name": "body",
                "type": "dense",
                "space_id": "dense",
                "vector": v.tolist(),
            },
            {
                "name": "terms",
                "type": "sparse",
                "space_id": "terms",
                "indices": sparse.indices.tolist(),
                "values": sparse.data.tolist(),
            },
            {
                "name": "phrases",
                "type": "multivector",
                "space_id": "phrases",
                "vectors": [lookup[p].tolist() for p in phrases[i]],
            },
        ]
        rows.append(parts)
    return encoder.space_id, rows[: len(documents)], rows[len(documents) :]


def run():
    root = Path(__file__).parent
    original = json.loads((root / "cases.json").read_text())
    fixture = json.loads((root / "hybrid.json").read_text())
    documents = original["documents"]
    for i, (topic, obj) in enumerate(product(fixture["topics"], fixture["objects"])):
        documents[f"background-{i}"] = topic + " " + obj
    train, test = original["judgments"], fixture["judgments"]
    k = original["limit"]
    model, parts, queries = inputs(documents, [case["seed"] for case in train + test])
    with TemporaryDirectory() as temp:
        path = Path(temp) / "cases.sqlite"
        store.initialize(path)
        svc = engine.Engine()
        with closing(store.connect(path)) as db, db:
            for key, data in zip(documents, parts, strict=True):
                svc.document(
                    db, "cases", key, 1, {"visibility": "public", "parts": data}
                )
            snapshot = svc.catalog(db, "cases")
    docs = snapshot.public_docs
    options = feed.Settings()
    groups = feed.clusters(docs, options)

    def draw(index, seed, spaces=(), *, exact=False, control="greedy", vw=None):
        selected = (
            [p for p in queries[index] if not spaces or p["space_id"] in spaces]
            if index is not None
            else []
        )
        blocks = vectors.parse(selected)
        refs = {space: [(b.rows[0], 1.0)] for space, b in blocks.items()}
        interests = {
            space: (1.0, {space: vectors.center(b)}) for space, b in blocks.items()
        }
        settings = feed.Settings(retrieval_mode="exact" if exact else "cascade")
        decision = feed.Selection(groups, settings, interests, control=control)
        items, audit = ranking.rank(
            docs,
            refs,
            [],
            {},
            {},
            k,
            seed,
            model=vw,
            decision=decision,
            indexes=snapshot.indexes,
        )
        return [d["document_id"] for d in items], audit

    # Isolated feature/replay exercise only. No deployed model or observed outcomes.
    records = []
    for i, case in enumerate(train):
        for r in range(4):
            ids, audit = draw(i, 100 + i * 4 + r, control=None)
            records.append(
                {
                    "actor": str((i, r)),
                    "audit": audit,
                    "rewards": [int(doc in case["grades"]) for doc in ids],
                }
            )
    vw = ranking.train_policy(records)
    if not vw:
        raise ValueError("No matched VW fixture")
    details = defaultdict(list)
    for j, case in enumerate(test):
        index = len(train) + j
        grades = dict.fromkeys(documents, 0)
        grades.update(case["grades"])
        exact, _ = draw(index, j, exact=True)
        cascade, log = draw(index, j)
        pool = {c["document_id"] for c in log["candidates"]}
        reciprocal = defaultdict(float)
        orders = {
            "exact": exact,
            "cascade": cascade,
            "random": draw(None, j, control="random")[0],
            "empty": draw(None, j)[0],
            "shuffled": draw(len(train) + (j + 1) % len(test), j)[0],
            "dense_sparse": draw(index, j, ("dense", "terms"))[0],
            "prior_feed": draw(index, j, control=None)[0],
            "fixture_vw": draw(index, j, control=None, vw=vw)[0],
        }
        for space in ("dense", "terms", "phrases"):
            ids, audit = draw(index, j, [space])
            orders[space] = ids
            for rank, c in enumerate(audit["candidates"], 1):
                if c["prior"] > 0:
                    reciprocal[c["document_id"]] += 1 / (60 + rank)
        orders["rrf"] = sorted(reciprocal, key=reciprocal.__getitem__, reverse=True)[:k]
        for name, ids in orders.items():
            row = relevance(ids, grades, k)
            row["distinct_groups"] = len({groups[d] for d in ids})
            if name == "cascade":
                row["candidate_recall"] = len(pool.intersection(exact)) / len(exact)
                row["rerank_pool"] = log["retrieval"]["rerank_pool"]
            details[name].append({"query": case["seed"], "ids": ids, "metrics": row})
    return {
        "model": model,
        "documents": len(docs),
        "k": k,
        "description": "Authored queries, TF-IDF, whole-text and phrase Granite vectors. Fixture VW uses development labels only. No user outcomes.",
        "methods": {
            name: summarize([row["metrics"] for row in rows])
            for name, rows in details.items()
        },
        "details": details,
    }
