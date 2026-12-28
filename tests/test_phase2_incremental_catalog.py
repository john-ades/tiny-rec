"""Verify incremental catalog reads against the same SQLite state loaded from scratch."""

import sqlite3
import time
from contextlib import closing

import numpy as np
import pytest

from tiny_rec import engine, store, vectors

PUBLIC = {"visibility": "public", "parts": [{"space_id": "d", "vector": [1, 0]}]}
REQUEST = {
    "actor": {"kind": "user", "id": "reader"},
    "request_id": "test",
    "surface": "home",
    "eligibility": {"mode": "public"},
    "limit": 7,
}


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "catalog.sqlite"
    store.initialize(path)
    with closing(store.connect(path)) as connection:
        with connection:
            engine.write_policy(
                connection,
                "app",
                "home",
                {
                    "revision": 1,
                    "actions": {},
                    "feed": {"dense_first": False, "interest_similarity": 0.3},
                    "context_matches": {
                        "locale": {"document_field": "tags", "boost": 0.15}
                    },
                },
            )
        yield connection


def _draw(core, db, request):
    # Discard all decision writes so the other engine must actually rank the
    # same request from the same state instead of replaying an idempotent hit.
    # The embedded reader uses its committed snapshot. SQLite starts a
    # transaction on the first decision write.
    assert not db.in_transaction
    try:
        response = core.recommend(db, "app", request, 1000)
        audit = store.loads(
            db.execute(
                "SELECT audit FROM decisions WHERE app=? AND request_id=?",
                ("app", request["request_id"]),
            ).fetchone()[0]
        )
        del response["decision_id"], audit["timing_ms"]
        for item in response["items"]:
            del item["impression_token"]
        return response, audit
    finally:
        db.rollback()


def _hybrid(i, *, public=True):
    rng = np.random.default_rng(i)
    return {
        "visibility": "public" if public else "restricted",
        "metadata": {"cluster": f"group-{i % 31}", "tags": [f"lang-{i % 5}"]},
        "parts": [
            {"space_id": "d", "vector": rng.normal(size=17).tolist()},
            {
                "space_id": "s",
                "type": "sparse",
                "indices": [2**40, i % 11],
                "values": [0.25, (i % 7 + 1) / 8],
            },
            {
                "space_id": "m",
                "type": "multivector",
                "vectors": rng.normal(size=(2, 19)).tolist(),
            },
        ],
    }


def test_mixed_transactions_match_cold_decisions(db, tmp_path):
    core = engine.Engine()
    original = [f"d{i:04}" for i in range(2000)]
    prefixes = ("a", "d0987", "z")
    added = [f"{prefixes[i % 3]}-{i:02}" for i in range(50)]
    with db:
        for i, key in enumerate(original):
            core.document(db, "app", key, 1, _hybrid(i, public=i % 3 != 0), now=100)
    first = core.catalog(db, "app")
    assert first.delta is None

    # Mutations by a different connection must also be picked up.
    with closing(store.connect(tmp_path / "catalog.sqlite")) as writer:
        with writer:
            for i, key in enumerate(added):
                core.document(writer, "app", key, 1, _hybrid(i + 2000), now=200)
        inserted = core.catalog(db, "app")
        assert inserted.base is first.base and inserted.delta.n == 50
        with writer:
            for i, key in enumerate(original[:50]):
                core.document(
                    writer, "app", key, 2, _hybrid(i + 3000, public=i % 3 == 0), now=300
                )
        updated = core.catalog(db, "app")
        assert updated.delta.n == 100
        with writer:
            for key in original[50:80] + added[:10]:
                core.document(writer, "app", key, 3, None)
            core.document(writer, "app", "future", 1, None)
        removed = core.catalog(db, "app")
        assert removed.lookup("future") is None and removed.delta.n == 90
        with writer:
            core.document(writer, "app", "future", 2, _hybrid(4000), now=400)
            writer.executemany(
                "INSERT INTO states VALUES ('app','user:hidden',?,'hide',1,1,-0.4,1)",
                [(added[-1],), (original[100],)],
            )

    snap = core.catalog(db, "app")
    fresh = engine.Engine()
    cold = fresh.catalog(db, "app")
    assert snap.base is first.base and snap.delta.n == 91
    assert not snap.base_alive.flags.writeable and not snap.base_alive[:80].any()
    assert snap.base_alive[80:].all()
    assert (
        first.base_alive.all()
        and original[50] in first.docs
        and added[0] in inserted.docs
    )
    assert snap.docs["future"]["published"] == 400
    assert snap.docs["d0000"]["published"] == 100
    assert list(snap.docs) == list(cold.docs)
    assert list(snap.public) == list(cold.public)
    assert [d["id"] for d in snap.public_docs] == list(cold.public)
    assert snap.spaces == cold.spaces
    assert snap.lookup(added[0]) is None and snap.lookup(original[50]) is None
    assert snap.lookup(added[-1])[0] is snap.delta
    assert snap.lookup(original[-1])[0] is snap.base

    for i in range(20):
        req: dict = dict(
            REQUEST, request_id=f"compare-{i}", context={"locale": f"lang-{i % 5}"}
        )
        if i % 2:
            req["eligibility"] = {
                "mode": "allowlist",
                "document_ids": [*reversed(added), *original[:130], "future", "absent"],
            }
        if i % 4 >= 2:
            req["actor"] = {"kind": "user", "id": "hidden"}
        if i % 3 != 0:
            req["seed_document_ids"] = [added[12 + i], original[105 + i], "future"]
        if i % 3 != 1:
            req["seed_vectors"] = _hybrid(i + 5000)["parts"]
        response, audit = _draw(core, db, req)
        assert len(response["items"]) == req["limit"]
        assert set(audit["retrieval"]["scored"]) == {"d", "s", "m"}
        if i % 4 >= 2:
            assert not {added[-1], original[100]} & {
                c["document_id"] for c in audit["candidates"]
            }
        expected, expected_audit = _draw(fresh, db, req)
        assert response == expected
        assert audit == expected_audit


def test_rollback_and_reused_generations(db):
    core = engine.Engine()
    with db:
        core.document(db, "app", "first", 1, PUBLIC)
    old = core.catalog(db, "app")
    db.execute("BEGIN IMMEDIATE")
    for key in ("x", "y", "z"):
        core.document(db, "app", key, 1, PUBLIC)
    db.rollback()
    assert core.catalog(db, "app").generation == 1
    assert list(core.catalog(db, "app").docs) == ["first"]
    assert [i["document_id"] for i in _draw(core, db, REQUEST)[0]["items"]] == ["first"]
    assert db.execute("SELECT count(*) FROM catalog_changes").fetchone()[0] == 1

    # Read uncommitted state from an embedded transaction. After rollback the
    # same generation, ID and revision can be reused with different content.
    db.execute("BEGIN IMMEDIATE")
    core.document(db, "app", "first", 2, None)
    assert not core.catalog(db, "app").docs
    db.rollback()
    with db:
        core.document(db, "app", "first", 2, PUBLIC)
    current = core.catalog(db, "app")
    assert current.generation == 2 and current.docs["first"]["revision"] == 2
    assert old.docs["first"]["revision"] == 1


def test_read_only_snapshot_on_a_reused_connection(db):
    core = engine.Engine()
    with db:
        core.document(db, "app", "a", 1, PUBLIC)
    db.execute("PRAGMA query_only=ON")
    db.execute("BEGIN")
    assert list(core.catalog(db, "app").public) == ["a"]
    assert db.in_transaction
    assert not db.execute("SELECT 1 FROM sqlite_temp_master").fetchall()


def test_savepoint_snapshots_are_private_until_commit(db, tmp_path):
    core = engine.Engine()
    with db:
        core.document(db, "app", "stable", 1, PUBLIC)
    committed = core.catalog(db, "app")
    with closing(store.connect(tmp_path / "catalog.sqlite")) as reader:
        db.execute("BEGIN IMMEDIATE")
        core.document(db, "app", "outer", 1, PUBLIC)
        outer = core.catalog(db, "app")
        db.execute("SAVEPOINT nested")
        core.document(db, "app", "nested", 1, PUBLIC)
        discarded = core.catalog(db, "app")
        assert "nested" in discarded.public and "outer" in outer.public
        assert core.cache["app"] is committed
        assert core.catalog(reader, "app") is committed

        db.execute("ROLLBACK TO nested")
        core.document(db, "app", "nested", 1, dict(PUBLIC, visibility="restricted"))
        current = core.catalog(db, "app")
        assert current.generation == discarded.generation
        assert "nested" in current.docs and "nested" not in current.public
        db.execute("RELEASE nested")
        assert list(core.catalog(reader, "app").docs) == ["stable"]
        db.commit()
        published = core.catalog(reader, "app")
        assert list(published.docs) == ["nested", "outer", "stable"]
        assert list(published.public) == ["outer", "stable"]


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_carry_over_partial_spaces_and_multipart_offsets(db, dtype):
    core = engine.Engine(vector_dtype=dtype)
    with db:
        core.document(db, "app", "base", 1, _hybrid(0))
    first = core.catalog(db, "app")
    multipart = _hybrid(1)
    multipart["parts"].extend(_hybrid(2)["parts"])
    with db:
        core.document(db, "app", "carry", 1, multipart)
        core.document(db, "app", "end", 1, _hybrid(3))
    old = core.catalog(db, "app")
    # Interleave new rows with disjoint spaces and change the previous last row.
    sparse, tokens = _hybrid(4)["parts"][1:]
    with db:
        core.document(db, "app", "a", 1, {"visibility": "public", "parts": [sparse]})
        core.document(db, "app", "end", 2, {"visibility": "public", "parts": [tokens]})
    current = core.catalog(db, "app")
    assert current.base is first.base
    assert current.delta.ids == ("a", "carry", "end")
    assert current.delta.metadata_blobs[1] is old.delta.metadata_blobs[0]
    fresh = engine.Engine(vector_dtype=dtype)
    expected = fresh.catalog(db, "app")
    np.testing.assert_array_equal(
        current.indexes["d"].matrix, expected.indexes["d"].matrix
    )
    for key in current.docs:
        doc = current.docs[key]
        cold = expected.docs[key]
        assert set(doc["blocks"]) == set(cold["blocks"])
        for space, block in doc["blocks"].items():
            rows = cold["blocks"][space].rows
            for row, reference in zip(block.rows, rows, strict=True):
                np.testing.assert_equal(row, reference)
            np.testing.assert_equal(doc["center"][space], cold["center"][space])
    req = dict(REQUEST, seed_document_ids=["carry"])
    assert _draw(core, db, req) == _draw(fresh, db, req)


def test_threshold_compaction(db):
    core = engine.Engine()
    start = core.catalog(db, "app")
    for i in range(1, 601):
        with db:
            core.document(db, "app", str(i), 1, PUBLIC)
        snap = core.catalog(db, "app")
        if i == 512:
            assert snap.base is start.base and snap.delta.n == 512
        elif i == 513:
            assert snap.base is not start.base and snap.base.n == 513
            assert snap.delta is None and snap.base_alive.all()
    final = core.catalog(db, "app")
    assert final.delta.n == 87 and len(final.docs) == 600
    request = dict(REQUEST, seed_document_ids=["600"])
    assert _draw(core, db, request) == _draw(engine.Engine(), db, request)


def test_chunked_refresh_keeps_only_live_spaces(db):
    core = engine.Engine()
    with db:
        core.document(db, "app", "base", 1, _hybrid(1))
    original = core.catalog(db, "app")
    replacement = dict(PUBLIC, parts=[{"space_id": "new", "vector": [1, 0]}])
    with db:
        for i in reversed(range(501)):
            core.document(db, "app", str(i), 1, replacement)
        core.document(db, "app", "base", 2, None)
    # One bind for the app and up to 500 IDs per statement.
    db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 501)
    current = core.catalog(db, "app")
    cold = engine.Engine().catalog(db, "app")
    assert current.base is original.base and current.delta.n == 501
    assert current.delta.ids == cold.base.ids
    assert list(current.public) == list(cold.public)
    assert current.spaces == cold.spaces == {"new": ("dense", 2)}
    assert set(current.indexes) == {"new"}

    with db:
        core.document(db, "app", "99", 2, None)
    queries = []
    db.set_trace_callback(queries.append)
    try:
        after = core.catalog(db, "app")
    finally:
        db.set_trace_callback(None)
    assert "99" not in after.public and len(after.public) == 500
    reads = [sql for sql in queries if "FROM documents" in sql]
    assert reads and all("IN ('99')" in sql for sql in reads)


def test_gap_forces_full_reload_and_claim_clears_only_its_own_log(db):
    core = engine.Engine()
    with db:
        core.document(db, "app", "a", 1, PUBLIC)
        core.document(db, "app", "a", 1, PUBLIC)
        core.document(db, "other", "b", 1, PUBLIC)
    first = core.catalog(db, "app")
    assert first.generation == 1
    with db:
        core.document(db, "app", "c", 1, PUBLIC)
        core.document(db, "app", "d", 1, PUBLIC)
        core.document(db, "app", "e", 1, PUBLIC)
        db.execute("DELETE FROM catalog_changes WHERE app='app' AND generation=3")
        db.execute(
            "UPDATE documents SET vectors=?,vector_layout=NULL WHERE app='app' AND id='d'",
            (np.eye(1, 384, dtype="<f4").tobytes(),),
        )
    rebuilt = core.catalog(db, "app")
    assert rebuilt.base is not first.base and rebuilt.delta is None
    assert vectors.LEGACY in rebuilt.spaces
    with db:
        assert vectors.claim_legacy(db, "app", "claimed") == 1
    assert [tuple(r) for r in db.execute("SELECT * FROM catalog_changes")] == [
        ("other", 1, "b")
    ]
    claimed = core.catalog(db, "app")
    assert claimed.base is not rebuilt.base and claimed.delta is None
    assert "claimed" in claimed.spaces and vectors.LEGACY not in claimed.spaces


def test_change_log_is_bounded(db):
    core = engine.Engine()
    with db:
        core.document(db, "app", "a", 1, PUBLIC)
    first = core.catalog(db, "app")
    with db:
        for revision in range(2, 4353):
            core.document(db, "app", "a", revision, PUBLIC)
    coverage = db.execute(
        "SELECT min(generation),max(generation),count(*) FROM catalog_changes WHERE app='app'"
    ).fetchone()
    assert tuple(coverage) == (257, 4352, 4096)
    current = core.catalog(db, "app")
    assert current.base is not first.base and current.delta is None
    assert current.docs["a"]["revision"] == 4352


def test_single_refresh_under_15_ms(db, tmp_path, check_timing):
    core = engine.Engine()
    body = {"visibility": "public", "parts": [{"space_id": "d", "vector": [9] * 384}]}
    with db:
        core.document(db, "app", "d0", 1, body)
        db.executemany(
            """INSERT INTO documents (app,id,revision,fingerprint,body,vectors,length,vector_layout)
               SELECT app,?,revision,fingerprint,body,vectors,length,vector_layout
               FROM documents WHERE app='app' AND id='d0'""",
            ((f"d{i}",) for i in range(1, 50_000)),
        )
    original = core.catalog(db, "app")
    assert original.base.n == 50_000
    with db:
        core.document(db, "app", "d0", 2, body)
    # HTTP opens a new connection and pins the request transaction first.
    with closing(store.connect(tmp_path / "catalog.sqlite")) as reader:
        reader.execute("BEGIN IMMEDIATE")
        start = time.perf_counter()
        current = core.catalog(reader, "app")
        elapsed_ms = (time.perf_counter() - start) * 1000
    assert current.base is original.base and current.delta.n == 1
    assert current.docs["d0"]["revision"] == 2
    check_timing("Single document refresh", elapsed_ms, 15)
