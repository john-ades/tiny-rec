"""Serving budgets on a large catalog with a returning, multi-interest reader."""

import statistics
import time
import tracemalloc
from contextlib import closing

import numpy as np

from tiny_rec import engine, store, vectors


def _populate_topics(db, n, width):
    """Twelve broad subjects with ten subtopics each, in interleaved ID order."""
    rng = np.random.default_rng(632)
    topics = np.arange(120)
    centers = np.zeros((len(topics), width), np.float32)
    centers[:, 0] = 0.5
    centers[topics, 1 + topics // 10] = 0.7
    centers[topics, 13 + topics] = 0.5
    centers = vectors.unit(centers)
    layout = store.packed([["dense", "dense", width, [1]]])
    bodies = [
        store.packed({"visibility": "public", "metadata": {"cluster": f"g{j}"}})
        for j in topics
    ]

    def rows():
        for start in range(0, n, 2048):
            ids = np.arange(start, min(start + 2048, n))
            noise = rng.standard_normal((len(ids), width), dtype=np.float32)
            bank = vectors.unit(centers[ids % 120] + 0.024 * noise)
            for i, row in enumerate(bank, start):
                yield f"d{i:06}", bodies[i % 120], memoryview(row), layout

    with db:
        db.execute("INSERT INTO catalogs VALUES ('app',1)")
        db.execute(
            "INSERT INTO embedding_spaces VALUES ('app','dense','dense',?)", (width,)
        )
        db.executemany(
            """INSERT INTO documents(app,id,revision,fingerprint,body,vectors,length,vector_layout)
               VALUES ('app',?,1,'',?,?,0,?)""",
            rows(),
        )
        engine.write_policy(db, "app", "home", {"revision": 1, "actions": {}})
        db.execute(
            "INSERT INTO states VALUES ('app','user:reader','d020000','hidden',1,1,0,1)"
        )
        db.executemany(
            "INSERT INTO states VALUES ('app','user:reader',?,'saved',1,1,1,0)",
            ((f"d{i:06}",) for i in (0, 1, 10, 11, 20, 21)),
        )


def test_large_ivf_heap_and_warm_latency(tmp_path, check_timing):
    path = tmp_path / "topics.sqlite"
    store.initialize(path)
    core = engine.Engine(vector_dtype="float16", ivf_min_docs=150_000)
    with closing(store.connect(path)) as db:
        _populate_topics(db, 250_000, 384)
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            snapshot = core.catalog(db, "app")
            heap = tracemalloc.get_traced_memory()[0] - before
        finally:
            if not tracing:
                tracemalloc.stop()
        assert heap <= 275 * 2**20, heap / 2**20
        index = snapshot.indexes["dense"]
        ivf = index.ivf
        assert ivf is not None and index.centers is index.matrix
        overhead = sum(
            col.nbytes
            for col in (
                ivf.centroids,
                ivf.list_indptr,
                ivf.sketch_pos,
                ivf.pos_to_doc_row,
                index.doc_to_pos,
            )
        )
        assert overhead < 0.015 * index.matrix.nbytes
        request = {
            "actor": {"kind": "user", "id": "reader"},
            "surface": "home",
            "eligibility": {"mode": "public"},
            "limit": 10,
            "seed_document_ids": [
                f"d{i:06}" for i in (2, 3, 4, 5, 12, 13, 14, 22, 23, 24)
            ],
        }
        elapsed = []
        for i in range(12):
            start = time.perf_counter()
            with db:
                response = core.recommend(
                    db, "app", dict(request, request_id=str(i)), 1000
                )
            elapsed.append(1000 * (time.perf_counter() - start))
            assert len(response["items"]) == 10
        audit = store.loads(
            db.execute("SELECT audit FROM decisions WHERE request_id='11'").fetchone()[
                0
            ]
        )
        assert audit["retrieval"]["reference_count"] == 16
        assert 4096 <= audit["retrieval"]["scored"]["dense"] < 249_999
        assert all(c["document_id"] != "d020000" for c in audit["candidates"])
        # The first call builds the public inventory and the reader's hide delta.
        median = statistics.median(elapsed[1:])
        print(
            f"250k catalog {heap / 2**20:.2f} MiB, "
            f"{audit['retrieval']['scored']['dense']} rows scored, "
            f"warm p50 {median:.2f} ms"
        )
        check_timing("250k IVF warm p50", median, 25.0)
