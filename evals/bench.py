"""Local workload benchmark. Never writes to a supplied database."""

import importlib.metadata
import platform
import resource
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from packaging.requirements import Requirement

from tiny_rec import bandit, engine, learning, retrieval, store, vectors

from .metrics import distribution


def _peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def _footprint(granite):

    import tiny_rec

    pending = ["tiny-rec"]
    packages = {}
    while pending:
        dist = importlib.metadata.distribution(pending.pop())
        name = dist.metadata["Name"]
        if name in packages:
            continue
        packages[name] = sum(f.size or 0 for f in dist.files or [])
        for raw in dist.requires or []:
            req = Requirement(raw)
            if not req.marker or req.marker.evaluate({"extra": ""}):
                pending.append(req.name)
    root = Path(tiny_rec.__file__).parent
    files = []
    if granite:
        from huggingface_hub import try_to_load_from_cache

        from examples.granite_embeddings import GRANITE, REVISION

        files = [
            try_to_load_from_cache(GRANITE, f, revision=REVISION)
            for f in ("onnx/model.onnx", "tokenizer.json")
        ]
    if any(f.name.endswith(".pth") for f in importlib.metadata.files("tiny-rec") or []):
        packages["tiny-rec"] += sum(
            p.stat().st_size for p in root.iterdir() if p.is_file()
        )
    sizes = [Path(p).stat().st_size for p in files if isinstance(p, str)]
    model = sum(sizes) if files and len(sizes) == len(files) else None
    return {
        "distributions": packages,
        "runtime_packages_bytes": sum(packages.values()),
        "cached_encoder_bytes": model,
        "installed_plus_encoder_bytes": sum(packages.values()) + model
        if model
        else None,
    }


def timed(fn, n, workers=1):
    def run(i):
        start = time.perf_counter()
        fn(i)
        return 1000 * (time.perf_counter() - start)

    cpu = time.process_time()
    start = time.perf_counter()
    if workers == 1:
        vals = [run(i) for i in range(n)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            vals = list(pool.map(run, range(n)))
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - cpu
    return {
        "wall_s": elapsed,
        "per_second": n / elapsed,
        "cpu_ms_per_op": cpu * 1000 / n,
        "ms": distribution(vals),
    }


def _bytes(db):
    return (
        db.execute("PRAGMA page_count").fetchone()[0]
        * db.execute("PRAGMA page_size").fetchone()[0]
    )


def _batched_load(db, documents, batch_size, load):
    """Measure per-document throughput and per-transaction latency separately."""
    batches = (documents + batch_size - 1) // batch_size

    def publish(i):
        start = i * batch_size
        with db:
            load(start, min(start + batch_size, documents))

    stats = timed(publish, batches)
    stats["batch_size"] = batch_size
    stats["batch_ms"] = stats.pop("ms")
    stats["per_second"] = documents / stats["wall_s"]
    stats["cpu_ms_per_op"] *= batches / documents
    return stats


def _load_dense(db, documents, dimensions, rng):
    """Populate a fresh benchmark DB with the same normalized rows as HTTP."""
    space = "benchmark-vectors-v1"
    layout = store.packed([[space, "dense", dimensions, [1]]])
    # Reuse a bounded host vocabulary. Inferring singleton clusters for a
    # million random vectors would dominate the retrieval benchmark.
    tags = [
        store.packed({"visibility": "public", "metadata": {"cluster": str(i)}})
        for i in range(min(documents, 4096))
    ]

    def load(start, stop):
        if start == 0:
            db.execute(
                "INSERT INTO embedding_spaces VALUES ('bench',?,'dense',?)",
                (space, dimensions),
            )
        bank = vectors.unit(rng.normal(size=(stop - start, dimensions)))
        # These synthetic rows have no original HTTP request to fingerprint.
        db.executemany(
            """INSERT INTO documents(app,id,revision,body,vectors,length,vector_layout)
               VALUES ('bench',?,1,?,?,0,?)""",
            (
                (f"d{i}", tags[i % len(tags)], memoryview(row), layout)
                for i, row in enumerate(bank, start)
            ),
        )
        now = time.time()
        db.executemany(
            "INSERT INTO published VALUES ('bench',?,?)",
            ((f"d{i}", now) for i in range(start, stop)),
        )
        db.execute("INSERT OR REPLACE INTO catalogs VALUES ('bench',?)", (stop,))

    # Bound the temporary float64 matrices allocated by unit normalization.
    batch_size = max(1, min(2048, 1_048_576 // dimensions))
    return _batched_load(db, documents, batch_size, load)


def benchmark(
    documents=100,
    requests=25,
    limit=10,
    workers=1,
    granite=False,
    *,
    dimensions=384,
    terms=0,
    rows=0,
    retrieval_mode="cascade",
    ivf_min_docs=retrieval.DEFAULT_IVF_MIN_DOCS,
    fast_load=False,
):
    import psutil
    from fastapi.testclient import TestClient

    from tiny_rec.api import create_app

    if (
        min(documents, requests, limit, workers, dimensions) <= 0
        or min(terms, rows) < 0
    ):
        raise ValueError("all workload dimensions must be positive")
    if granite and (terms or rows or dimensions != 384):
        raise ValueError("Use precomputed vectors for mixed representation benchmarks")
    process = psutil.Process()
    idle = process.memory_info().rss
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "benchmark.sqlite"
        token = {
            "bench": {
                "app": "bench",
                "scopes": ["policy", "catalog", "recommend", "events"],
            }
        }
        start = time.perf_counter()
        app = create_app(path, token, ivf_min_docs=ivf_min_docs)
        startup = time.perf_counter() - start
        encoder = None
        if granite:
            from examples.granite_embeddings import GraniteEncoder

            encoder = GraniteEncoder()
        rng = np.random.default_rng(171)
        with (
            TestClient(app, headers={"Authorization": "Bearer bench"}) as client,
            closing(store.connect(path)) as db,
        ):
            mixed = bool(terms or rows)
            host_groups = mixed or fast_load
            extra: dict = {}
            client.put(
                "/v1/surfaces/home/policy",
                json={
                    "revision": 1,
                    "actions": {},
                    "feed": {
                        "retrieval_mode": retrieval_mode,
                        "dense_first": not mixed,
                    },
                },
            ).raise_for_status()
            initial = _bytes(db)

            def document(i):
                topic = (
                    "tomatoes",
                    "photography",
                    "architecture",
                    "baking",
                    "software",
                    "geology",
                    "water",
                    "elections",
                )[i % 8]
                payload = (
                    {
                        "space_id": encoder.space_id,
                        "vector": encoder.encode([f"Guide {i} about {topic}"])[
                            0
                        ].tolist(),
                    }
                    if encoder
                    else {
                        "vector": rng.normal(size=dimensions).tolist(),
                        "space_id": "benchmark-vectors-v1",
                    }
                )
                parts = [{"name": "title", **payload}]
                if terms:
                    parts.append(
                        {
                            "name": "terms",
                            "type": "sparse",
                            "space_id": "words",
                            "indices": (
                                rng.choice(terms * 100, terms, replace=False) + 2**35
                            ).tolist(),
                            "values": rng.random(terms).tolist(),
                        }
                    )
                if rows:
                    parts.append(
                        {
                            "name": "patch",
                            "type": "multivector",
                            "space_id": "patch",
                            "vectors": rng.normal(size=(rows, 32)).tolist(),
                        }
                    )
                if mixed and i == 0:
                    extra["seed_vectors"] = parts
                return {
                    "revision": 1,
                    "visibility": "public",
                    "parts": parts,
                    **({"metadata": {"cluster": str(i)}} if host_groups else {}),
                }

            def publish(i):
                client.put(
                    f"/v1/documents/d{i}",
                    json=document(i),
                ).raise_for_status()

            if fast_load and not mixed:
                # A cold request without a reference would skip dense retrieval.
                extra["seed_document_ids"] = ["d0"]
            if not fast_load:
                indexing = timed(publish, documents)
            elif not (mixed or granite):
                indexing = _load_dense(db, documents, dimensions, rng)
            else:
                loader = engine.Engine(ivf_min_docs=ivf_min_docs)

                def load(start, stop):
                    for i in range(start, stop):
                        loader.document(db, "bench", f"d{i}", 1, document(i))

                indexing = _batched_load(db, documents, 1024, load)
            published = _bytes(db)
            responses = {}

            def request(i):
                result = client.post(
                    "/v1/recommend",
                    json={
                        "request_id": str(i),
                        "actor": {"kind": "user", "id": str(i)},
                        "surface": "home",
                        "limit": limit,
                        "eligibility": {"mode": "public"},
                        **extra,
                    },
                )
                result.raise_for_status()
                responses[i] = result.json()["items"][0]

            cold = timed(lambda _: request(-1), 1)
            warm_bytes = _bytes(db)
            loaded = process.memory_info().rss
            warm = timed(request, requests, workers)
            decided = _bytes(db)

            def event(i):
                card = responses[i]
                result = client.post(
                    "/v1/events",
                    json={
                        "actor": {"kind": "user", "id": str(i)},
                        "surface": "home",
                        "policy_revision": 1,
                        "events": [
                            {
                                "event_id": str(i),
                                "action": "$visible",
                                "impression_token": card["impression_token"],
                                "document_id": card["document_id"],
                                "occurred_at": datetime.now(UTC).isoformat(),
                            }
                        ],
                    },
                )
                result.raise_for_status()
                if result.json()["results"][0]["status"] != "accepted":
                    raise ValueError("visibility was not accepted")

            events = timed(event, requests, workers)
            final = _bytes(db)

            def repeat(i):
                result = client.post(
                    "/v1/recommend",
                    json={
                        "request_id": f"repeat-{i}",
                        "actor": {"kind": "user", "id": str(i)},
                        "surface": "home",
                        "limit": limit,
                        "eligibility": {"mode": "public"},
                        **extra,
                    },
                )
                result.raise_for_status()

            returning = timed(repeat, requests, workers)
            repeat_bytes = _bytes(db)
            restart = timed(lambda _: store.initialize(path), 1)
            integrity = db.execute("PRAGMA quick_check").fetchone()[0]
            loaded_with_users = process.memory_info().rss
            cold_retrieval = store.loads(
                db.execute(
                    "SELECT audit FROM decisions WHERE app='bench' AND request_id='-1'"
                ).fetchone()[0]
            )["retrieval"]
            return {
                "documents": documents,
                "requests": requests,
                "limit": limit,
                "workers": workers,
                "input": {
                    "dense": dimensions,
                    "terms": terms,
                    "rows": rows,
                    "mode": retrieval_mode,
                    "seeded": bool(extra),
                    "host_groups": host_groups,
                    "ivf_min_docs": ivf_min_docs,
                    "fast_load": fast_load,
                },
                "retrieval": cold_retrieval,
                "encoder": "granite" if granite else "precomputed_vectors",
                "host": platform.platform(),
                "startup_s": startup,
                "indexing": indexing,
                "cold": cold,
                "recommend": warm,
                "returning": returning,
                "events": events,
                "reopen": restart,
                "integrity": integrity,
                "storage_bytes": {
                    "document": (published - initial) / documents,
                    "first_decision": warm_bytes - published,
                    "decision_new_actor": (decided - warm_bytes) / requests,
                    "event": (final - decided) / requests,
                    "returning_decision": (repeat_bytes - final) / requests,
                    "user_with_two_feeds_and_event": (repeat_bytes - warm_bytes)
                    / requests,
                    "db": repeat_bytes,
                },
                "rss_bytes": {
                    "idle": idle,
                    "loaded": loaded,
                    "peak": _peak(),
                    "end": loaded_with_users,
                    "loaded_delta_per_document": (loaded - idle) / documents,
                    "workload_delta_per_user": (loaded_with_users - loaded) / requests,
                },
                "footprint": _footprint(granite),
            }


def training(source, scope, as_of):
    """Measure training and activation against a private copy of captured events."""
    result = {}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "copy.sqlite"
        with closing(store.connect(path)) as db:
            source.backup(db)
            for name, module in (("logistic", learning), ("vw", bandit)):
                with db:
                    start = time.perf_counter()
                    cpu = time.process_time()
                    info = module.train(db, *scope, as_of)
                    result[name] = {
                        "train_s": time.perf_counter() - start,
                        "cpu_s": time.process_time() - cpu,
                        "status": info["status"],
                        "counts": info["counts"],
                        "process_peak_bytes": _peak(),
                    }
                    if info["version"] is not None:
                        table, field = (
                            ("scorers", "artifact")
                            if name == "logistic"
                            else ("vw_versions", "model")
                        )
                        result[name]["model_bytes"] = db.execute(
                            f"SELECT length(cast({field} as blob)) FROM {table} WHERE app=? AND surface=? AND policy_revision=? AND version=?",
                            (*scope, info["version"]),
                        ).fetchone()[0]
                        start = time.perf_counter()
                        module.promote(db, *scope, info["version"])
                        result[name]["activation_s"] = time.perf_counter() - start
    return result
