"""Graph overlays must preserve decisions, WAL isolation and sparse traversal costs."""

import sys
import tracemalloc
from contextlib import closing
from dataclasses import fields
from statistics import median
from time import perf_counter

import numpy as np
import pytest
import test_profile_deletion as profiles
from test_phase2_incremental_catalog import REQUEST, _draw

from tiny_rec import engine, graph_walk, retrieval, store

serving_api = profiles.serving_api
populated = profiles.populated
admin = profiles.admin

GRAPH = {"type": "graph", "space_id": "g", "edges": []}
PUBLIC = {"visibility": "public", "parts": [GRAPH]}


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "graph.sqlite"
    store.initialize(path)
    with closing(store.connect(path)) as connection:
        yield connection


def edge(source, target, rev=1, **kwargs):
    return {"source_id": source, "target_id": target, "revision": rev, **kwargs}


def mutate(core, db, rows):
    result = core.edges(db, "app", {"space_id": "g", "edges": rows})
    assert result["applied"] == len(rows)


def hybrid(i):
    return {
        "visibility": "public",
        "metadata": {"kind": "movie", "region": str(i % 3), "cluster": str(i % 71)},
        "parts": [
            {
                "space_id": "d",
                "vector": np.random.default_rng(i).normal(size=9).tolist(),
            },
            {"space_id": "s", "type": "sparse", "indices": [i % 19], "values": [1]},
        ],
    }


def check_decisions(core, db, phase):
    # _draw rolls back decisions, ensuring a second draw instead of a replay.
    # Only fresh impression tokens, decision IDs and timing are discarded.
    fresh = engine.Engine()
    warm = core.catalog(db, "app")
    cold = fresh.catalog(db, "app")
    assert warm.spaces == cold.spaces
    for key in ("d0", "d1", "d7", "d45", "d1777"):
        assert warm.docs[key]["center"]["g"] == pytest.approx(
            cold.docs[key]["center"]["g"], abs=1e-6
        )
    bridged = False
    for i, seeds in enumerate([[], ["d0"], ["b0", "b3"], ["d1", "d45"], ["new", "d7"]]):
        request: dict = dict(
            REQUEST, request_id=f"phase-{phase}-{i}", seed_document_ids=seeds
        )
        if i >= 2:
            request["eligibility"] = {
                "mode": "public",
                "tags": {"kind": "movie", "region": str(i % 3)},
            }
        actual, audit = _draw(core, db, request)
        expected, reference = _draw(fresh, db, request)
        assert len(actual["items"]) == request["limit"]
        assert actual == expected
        bridged |= any("via_document_id" in item for item in actual["items"])
        assert set(audit["retrieval"]["scored"]) == {"d", "s", "g"}
        for slot, other in zip(audit["slots"], reference["slots"], strict=True):
            assert slot["probability"] == other["probability"]
            assert slot["support"] == other["support"]
        for row, other in zip(
            audit["candidates"], reference["candidates"], strict=True
        ):
            assert row["document_id"] == other["document_id"]
            assert row.get("via_document_id") == other.get("via_document_id")
            assert row["prior"] == pytest.approx(other["prior"], abs=1e-6)
    assert bridged


def test_incremental_hybrid_draws_match_compacted_catalog(db, tmp_path):
    core = engine.Engine()
    with db:
        engine.write_policy(
            db,
            "app",
            "home",
            {
                "revision": 1,
                "actions": {},
                "feed": {"space_weights": {"d": 1, "s": 1, "g": 8}},
            },
        )
        for i in range(2000):
            core.document(db, "app", f"d{i}", 1, hybrid(i), now=100)
        mutate(core, db, [edge(f"d{i}", f"b{i % 500}") for i in range(2000)])
        db.executemany(
            "INSERT INTO states VALUES ('app','user:reader',?,'like',1,1,?,?)",
            [("d1", 1, 0), ("d7", -0.5, 0), ("d2", 0, 1)],
        )
    first = core.catalog(db, "app")
    assert len(first.indexes["g"].latent_ids) == 500
    with closing(store.connect(tmp_path / "graph.sqlite")) as writer:
        # New latent node, parallel and reversed pairs, a one-way edge and a deletion.
        with writer:
            mutate(
                core,
                writer,
                [
                    edge("d0", "b0", 2, weight=2.7, reverse_weight=0),
                    edge("d0", "b0", relation="cast", weight=0.7),
                    edge("b0", "d0", weight=0.23),
                    edge("d45", "b45", 2, deleted=True),
                    edge("d45", "new"),
                    edge("d7", "new"),
                ],
            )
        reads = []
        db.set_trace_callback(reads.append)
        try:
            updated = core.catalog(db, "app")
        finally:
            db.set_trace_callback(None)
        assert updated.base is first.base
        assert not any("vectors" in sql.lower() for sql in reads)
        check_decisions(core, db, 1)

        with writer:
            core.document(writer, "app", "b0", 1, PUBLIC, now=200)
            core.document(writer, "app", "b3", 1, None)
            core.document(writer, "app", "d5", 2, None)
            replaced = hybrid(2007)
            replaced["parts"].append(
                dict(GRAPH, edges=[{"relation": "tag", "target_id": "b0"}])
            )
            core.document(writer, "app", "d7", 2, replaced, now=200)
        assert core.catalog(db, "app").base is first.base
        check_decisions(core, db, 2)

        # Cross the 2048-triple limit cumulatively, never in one transaction.
        for phase, (start, end) in enumerate([(0, 700), (700, 2200)], 3):
            with writer:
                mutate(
                    core,
                    writer,
                    [
                        edge(
                            f"d{i % 2000}",
                            f"b{(i // 2000 + i * 13 + 17) % 500}",
                            relation="more",
                        )
                        for i in range(start, end)
                    ],
                )
            current = core.catalog(db, "app")
            assert (current.base is first.base) == (phase == 3)
            check_decisions(core, db, phase)

        with writer:
            core.document(writer, "app", "b0", 2, None)
            core.document(writer, "app", "b3", 2, PUBLIC, now=300)
            core.document(writer, "app", "d5", 3, hybrid(5), now=300)
            mutate(
                core,
                writer,
                [edge("d45", "b45", 3), edge("d7", "new", 2, deleted=True)],
            )
        check_decisions(core, db, 5)


def test_private_edge_reads_rollback_and_reused_generation(db, tmp_path):
    core = engine.Engine()
    with db:
        core.document(db, "app", "a", 1, PUBLIC)
        mutate(core, db, [edge("a", "kept")])
    original = core.catalog(db, "app")

    def neighbors(snapshot):
        return set(snapshot.docs["a"]["center"]["g"]) - {"a"}

    db.execute("BEGIN IMMEDIATE")
    mutate(core, db, [edge("a", "rolled-back")])
    assert neighbors(core.catalog(db, "app")) == {"kept", "rolled-back"}
    db.rollback()
    assert core.catalog(db, "app") is original
    with closing(store.connect(tmp_path / "graph.sqlite")) as reader:
        db.execute("BEGIN IMMEDIATE")
        mutate(core, db, [edge("a", "outer")])
        db.execute("SAVEPOINT nested")
        mutate(core, db, [edge("a", "discarded")])
        discarded = core.catalog(db, "app")
        assert neighbors(discarded) == {"kept", "outer", "discarded"}
        assert core.cache["app"] is original and core.catalog(reader, "app") is original
        db.execute("ROLLBACK TO nested")
        mutate(core, db, [edge("a", "committed")])
        current = core.catalog(db, "app")
        assert current.generation == discarded.generation
        assert neighbors(current) == {"kept", "outer", "committed"}
        db.execute("RELEASE nested")
        assert core.catalog(reader, "app") is original
        db.commit()
        assert neighbors(core.catalog(reader, "app")) == neighbors(current)
    assert neighbors(original) == {"kept"}


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_deleting_heavy_edge_preserves_tiny_degree_and_final_removal(db, dtype):
    # A rounded degree cannot safely be used to subtract a large stored edge.
    # Even a small rounding residue can keep a whole space in the denominator.
    core = engine.Engine(vector_dtype=dtype)
    with db:
        for i, name in enumerate("abc"):
            core.document(db, "app", name, 1, hybrid(i))
        mutate(core, db, [edge("a", "b", weight=100), edge("a", "c", weight=5e-6)])
    core.catalog(db, "app")
    for target in ("b", "c"):
        with db:
            mutate(core, db, [edge("a", target, 2, deleted=True)])
        warm = core.catalog(db, "app")
        cold = engine.Engine(vector_dtype=dtype).catalog(db, "app")
        assert warm.spaces == cold.spaces
        if target == "b":
            for direction in ("in_degree", "out_degree"):
                degrees = []
                for snapshot in (warm, cold):
                    index = snapshot.indexes["g"]
                    codes = np.array([index.vertex("a")], dtype=np.int32)
                    degrees.append(getattr(index, direction)(codes)[0])
                assert degrees[0] == degrees[1] > 0
        else:
            assert "g" not in warm.spaces


def test_subset_readout_ignores_reached_vertices_outside_scored_rows(db):
    core = engine.Engine()
    with db:
        for name in "abcd":
            core.document(db, "app", name, 1, PUBLIC)
    core.catalog(db, "app")
    with db:
        mutate(
            core,
            db,
            [
                edge("a", "b", reverse_weight=0),
                edge("a", "d", weight=2, reverse_weight=0),
            ],
        )
    for reader in (core, engine.Engine()):
        snapshot = reader.catalog(db, "app")
        for rows, expected in (
            ([0, 1], [0, 0.07]),  # d falls beyond the last scored row.
            ([2, 3], [0, 0.14 / 2**0.35]),  # b must not be written to c.
        ):
            result = retrieval.score(
                snapshot.public_docs,
                rows,
                "g",
                [(("vertex", "a"), 1)],
                snapshot.indexes,
            )
            assert result.raw == pytest.approx(expected)
            assert result.positive == pytest.approx([0, 0.5])
            assert result.via[0] is None and result.via[1] == "a"


def test_standalone_mutation_during_draw_invalidates_stale_bridge(
    db, tmp_path, monkeypatch
):
    core = engine.Engine()
    with db:
        engine.write_policy(db, "app", "home", {"revision": 1, "actions": {}})
        for key in ("a", "b", "c"):
            core.document(db, "app", key, 1, PUBLIC)
        mutate(core, db, [edge("a", "bridge"), edge("b", "bridge")])
    compute = core._compute_recommend
    attempts = []

    def race(state):
        decision = compute(state)
        attempts.append(
            {
                i["document_id"]
                for i in decision.response["items"]
                if i.get("via_document_id") == "bridge"
            }
        )
        if len(attempts) == 1:
            with db:
                mutate(
                    core,
                    db,
                    [edge("b", "bridge", 2, deleted=True), edge("c", "bridge")],
                )
        return decision

    monkeypatch.setattr(core, "_compute_recommend", race)
    result = core.recommend_concurrent(
        lambda: store.connect(tmp_path / "graph.sqlite"),
        "app",
        dict(REQUEST, seed_document_ids=["a"]),
        1000,
    )
    assert len(attempts) == 2
    assert attempts[0] - attempts[1] == {"b"} and attempts[1] - attempts[0] == {"c"}
    assert {item["impression_token"] for item in result["items"]} == {
        row[0] for row in db.execute("SELECT token FROM impressions")
    }


def test_profile_erasure_preserves_catalog_graph(populated, admin, serving_api):
    client, *_, envelope, event = serving_api
    client.post(
        "/v1/edges", json={"space_id": "g", "edges": [edge("apple", "mint")]}
    ).raise_for_status()
    with closing(store.connect(populated)) as connection:

        def snapshot():
            return [
                connection.execute(f"SELECT * FROM {table}").fetchall()
                for table in ("catalogs", "graph_edges", "graph_changes")
            ]

        before = snapshot()
        assert all(before)
        undo = event("undo-hide", "hide", value=False, state_revision=2)
        response = client.post(
            "/v1/events",
            json=dict(envelope, actor=profiles.TARGET, events=[undo]),
        )
        assert response.raise_for_status().json()["results"][0]["status"] == "accepted"
        assert snapshot() == before
        assert all(profiles._rows(connection, "one", "user:target").values())
        result = admin.delete(
            profiles.URL, params=profiles.TARGET, headers=profiles.ERASE
        )
        assert result.raise_for_status().json() == {"deleted": True}
        assert not any(profiles._rows(connection, "one", "user:target").values())
        assert snapshot() == before


def populate_power_law(core, db):
    # Clone a graph-only document and stream six attachments per vertex in SQLite.
    # Four local links preserve short paths. The two x**8 samples from a modular
    # permutation have a long tail, with >20,000 incoming edges at vertex zero.
    core.document(db, "app", "00000", 1, PUBLIC)
    db.execute("""
        WITH RECURSIVE seq(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM seq WHERE i<99999)
        INSERT INTO documents (app,id,revision,fingerprint,body,vectors,length,vector_layout)
        SELECT app,printf('%05d',i),revision,fingerprint,body,vectors,length,vector_layout
        FROM documents CROSS JOIN seq WHERE app='app' AND id='00000'
    """)
    db.execute(
        """
        WITH links(k) AS (VALUES (1),(2),(3),(4),(5),(6)),
        samples AS (
            SELECT id,k,(CAST(id AS INTEGER)*61803 + k*43117) % 100000 / 100000.0 AS x
            FROM documents CROSS JOIN links WHERE app='app'
        ), pairs AS (
            SELECT id,printf('%05d', CASE WHEN k<=4 THEN (id+k)%100000
                   ELSE CAST(100000*x*x*x*x*x*x*x*x AS INTEGER) END) AS target
            FROM samples
        )
        INSERT OR IGNORE INTO graph_edges
            (app,space,source_id,relation,target_id,revision,fingerprint,weight,reverse_weight,alive)
        SELECT 'app','g',id,'related',target,1,?,1,1,1 FROM pairs WHERE id<>target
    """,
        (store.digest([False, 1.0, 1.0]),),
    )


def test_center_weight_cutoff_breaks_hub_ties_across_segments_by_id(db):
    core = engine.Engine()
    names = [f"node:{i:04}" for i in range(1000)]
    with db:
        core.document(db, "app", "hub", 1, PUBLIC)
        for doc in names[::2]:
            core.document(db, "app", doc, 1, PUBLIC)
        mutate(core, db, [edge("hub", name) for name in reversed(names)])
    initial = core.catalog(db, "app")
    assert set(initial.docs["hub"]["center"]["g"]) == {"hub", *names[:64]}
    with db:
        core.document(db, "app", names[1], 1, PUBLIC)
        core.document(db, "app", names[4], 2, None)
        mutate(core, db, [edge("hub", "first"), edge("hub", names[-1], 2, weight=2)])
    warm = core.catalog(db, "app")
    assert warm.base is initial.base
    center = warm.docs["hub"]["center"]["g"]
    assert set(center) == {"hub", "first", names[-1], *names[:63]} - {names[4]}
    assert center == engine.Engine().catalog(db, "app").docs["hub"]["center"]["g"]


def test_power_law_heap_walk_and_refresh(db, check_timing):
    core = engine.Engine()
    with db:
        populate_power_law(core, db)
        # Refreshing a rounded degree must seek its incident edges, even
        # when a small fractional weight breaks the otherwise uniform sums.
        mutate(core, db, [edge("25000", "75555", relation="fractional", weight=5e-6)])
    snapshot = core.catalog(db, "app")
    index = snapshot.indexes["g"]
    assert index.n_docs == index.doc_count == 100_000
    assert 1_190_000 <= len(index.targets) <= 1_200_000
    assert np.diff(index.indptr).max() >= 20_000
    # Only the ID tuple and map are shared with the catalog. Every other
    # nonempty column is an owning array in this all-published graph.
    assert index.ids is snapshot.base.ids and index.id_to_row is snapshot.base.id_to_row
    assert not index.latent_ids and not index.latent_to_vertex
    heap = sys.getsizeof(index)
    for field in fields(index):
        value = getattr(index, field.name)
        if value is index.ids or value is index.id_to_row:
            continue
        if isinstance(value, np.ndarray):
            assert not value.flags.writeable
            heap += value.nbytes if value.base is not None else 0
        heap += sys.getsizeof(value)
    assert heap < 16 * 2**20
    refs = [
        (("vertex", f"{(i * 9973 + 25000) % 100000:05}"), 1 if i < 12 else -1)
        for i in range(16)
    ]
    elapsed = []
    for _ in range(35):
        start = perf_counter()
        pos = graph_walk.walk(index, refs, positive=True)
        neg = graph_walk.walk(index, refs, positive=False)
        elapsed.append((perf_counter() - start) * 1000)
        assert len(pos[0]) > 12 and len(neg[0]) > 4
    p50 = median(elapsed[5:])
    # Profile allocations outside the timed loop to catch catalog-sized scratch.
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        try:
            pos = graph_walk.walk(index, refs, positive=True)
            neg = graph_walk.walk(index, refs, positive=False)
            assert tracemalloc.get_traced_memory()[1] < 256 * 1024
        finally:
            tracemalloc.stop()
    _check_sparse_graph(snapshot, refs)
    with db:
        mutate(
            core,
            db,
            [
                edge(f"{i + 25000:05}", f"{i + 50000:05}", relation="new")
                for i in range(10)
            ],
        )
    start = perf_counter()
    updated = core.catalog(db, "app")
    refresh = (perf_counter() - start) * 1000
    assert updated.base is snapshot.base
    assert updated.indexes["g"].base is index
    _check_sparse_graph(updated, refs)
    assert "50000" in updated.docs["25000"]["center"]["g"]
    print(
        f"Graph heap {heap / 2**20:.2f} MiB, 16-reference p50 {p50:.3f} ms, refresh {refresh:.3f} ms"
    )
    check_timing("16-reference graph traversal p50", p50, 3.0)
    check_timing("10-edge graph refresh", refresh, 5.0)


@pytest.mark.parametrize("leaves,weight,kib", [(100_000, 0.001, 256), (6_000, 1, 600)])
def test_walk_budget_bounds_star_memory(db, leaves, weight, kib):
    core = engine.Engine(vector_dtype="float32")
    with db:
        core.document(db, "app", "root", 1, PUBLIC)
        db.execute(
            """WITH RECURSIVE leaf(i) AS (
                   VALUES(1) UNION ALL SELECT i+1 FROM leaf WHERE i < ?
               )
               INSERT INTO graph_edges
               (app,space,source_id,relation,target_id,revision,fingerprint,weight,reverse_weight,alive)
               SELECT 'app','g','root','related',printf('leaf:%d',i),1,?, ?,0,1 FROM leaf""",
            (leaves, store.digest([False, float(weight), 0.0]), weight),
        )
    index = core.catalog(db, "app").indexes["g"]
    refs = [(("vertex", "root"), 1)]
    assert index.out_count(np.array([0], np.int32)).item() == leaves
    assert index.out_degree(np.array([0], np.int32)).item() == pytest.approx(
        leaves * weight
    )
    graph_walk.walk(index, refs, positive=True)
    trace = not tracemalloc.is_tracing()
    if trace:
        tracemalloc.start()
    try:
        codes, scores, _ = graph_walk.walk(index, refs, positive=True)
        if trace:
            peak = tracemalloc.get_traced_memory()[1]
            assert peak < kib * 1024
    finally:
        if trace:
            tracemalloc.stop()
    if leaves > graph_walk.MAX_WALK_EDGES:
        assert not len(codes)
    else:
        assert len(codes) == leaves
        assert scores.sum() == pytest.approx(0.21)


def test_budgeted_multi_hub_walk_matches_cold_graph_after_promotion(db):
    core = engine.Engine()
    names = [f"hub:{i:02}" for i in range(30)]
    with db:
        core.document(db, "app", "root", 1, PUBLIC)
        mutate(
            core,
            db,
            [
                edge("root", name, weight={0: 0.5, 29: 2}.get(i, 1), reverse_weight=0)
                for i, name in enumerate(names)
            ],
        )
        db.execute(
            """WITH RECURSIVE leaf(i) AS (
                   VALUES(0) UNION ALL SELECT i+1 FROM leaf WHERE i < 999
               )
               INSERT INTO graph_edges
               (app,space,source_id,relation,target_id,revision,fingerprint,weight,reverse_weight,alive)
               SELECT app,space,target_id,'related',target_id || '/' || i,1,?,0.001,0,1
               FROM graph_edges CROSS JOIN leaf WHERE app='app' AND source_id='root'""",
            (store.digest([False, 0.001, 0.0]),),
        )
    base = core.catalog(db, "app").indexes["g"]
    with db:
        # Move the tied hubs on either side of the cutoff into negative codes.
        for name in ("hub:15", "hub:16"):
            core.document(db, "app", name, 1, PUBLIC)
        core.document(db, "app", "hub:01/0", 1, None)
        mutate(
            core,
            db,
            [
                edge("hub:01", "replacement", weight=0.001, reverse_weight=0),
                edge("hub:02", "hub:02/0", 2, deleted=True),
                edge("hub:02", "replacement", weight=0.001, reverse_weight=0),
                edge(
                    "hub:03",
                    "hub:03/0",
                    relation="other",
                    weight=0.002,
                    reverse_weight=0,
                ),
                edge("extra", "replacement"),
            ],
        )
    overlay = core.catalog(db, "app").indexes["g"]
    assert overlay.base is base
    cold = engine.Engine().catalog(db, "app").indexes["g"]
    for index in (overlay, cold):
        vertices = [*names, "root", "replacement", "extra", "hub:03/1"]
        codes = np.array([index.vertex(key) for key in vertices], np.int32)
        counts = index.out_count(codes)
        assert counts.dtype == np.int32
        assert counts.tolist() == [1000] * 30 + [30, 1, 1, 0]

    def walk(index):
        codes, values, via = graph_walk.walk(
            index, [(("vertex", "root"), 1)], positive=True
        )
        assert via is not None
        return {
            index.identifier(i): (score, index.identifier(bridge))
            for i, score, bridge in zip(codes, values, via, strict=True)
        }

    actual = walk(overlay)
    assert actual == walk(cold)
    # 30 initial links leave room for 16 hubs. Prefer the strongest hub
    # and then the first 15 tied IDs. Halted hubs retain absorbed mass.
    expanded = {key.split("/")[0] for key in actual if "/" in key}
    assert expanded == {"hub:29", *names[1:16]}
    assert actual["hub:16"] == (pytest.approx(0.3 * 0.7 / 30.5), "root")
    assert actual["hub:29/1"][1] == "hub:29"


def _check_sparse_graph(snapshot, refs):
    docs = snapshot.public_docs
    n = len(docs)
    index = snapshot.indexes["g"]
    rows = np.arange(n, dtype=np.int32)
    dense = retrieval.score_graph(docs, rows, refs, index)
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        try:
            sparse = retrieval.graph_signal(docs, "g", refs, index)
            peak = tracemalloc.get_traced_memory()[1]
            print(f"Sparse graph readout peak {peak / 1024:.1f} KiB")
            assert peak < 512 * 1024
        finally:
            tracemalloc.stop()
    else:
        sparse = retrieval.graph_signal(docs, "g", refs, index)
    assert sparse.members == n
    assert 0 < len(sparse.indices) < n // 2
    sample = np.union1d(sparse.indices, rows[::1000])
    assert retrieval.evidence(sample, {"g": dense}) == retrieval.evidence(
        sample, {"g": sparse}
    )
    for a, b in zip(
        retrieval.fuse(n, {"g": dense}, None),
        retrieval.fuse(n, {"g": sparse}, None, out=np.full(n, np.nan)),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


def test_sparse_graph_missing_zero_negative_and_subset(db):
    core = engine.Engine()
    with db:
        for key in "abcdef":
            core.document(db, "app", key, 1, PUBLIC)
        mutate(
            core,
            db,
            [
                edge("a", "b", reverse_weight=0),
                edge("a", "c", weight=100, reverse_weight=0),
                edge("d", "e", reverse_weight=0),
            ],
        )
    snapshot = core.catalog(db, "app")
    docs, index = snapshot.public_docs, snapshot.indexes["g"]
    n = len(docs)
    # Exclude a large positive graph hit. It must not affect the quartile.
    rows = np.array([0, 1, 3, 4, 5])
    ones = np.ones(n)
    dense = retrieval.Signal("dense", np.arange(n), ones, ones, ones, np.zeros(n))
    for refs in (
        [(("vertex", "d"), -1)],
        [(("vertex", "a"), 1), (("vertex", "d"), -1)],
    ):
        full = retrieval.score_graph(docs, rows, refs, index)
        sparse = retrieval.score_graph(docs, rows, refs, index, sparse=True)
        np.testing.assert_array_equal(sparse.members, rows)
        sample = np.arange(n)
        evidence = retrieval.evidence(sample, {"g": sparse})
        assert evidence == retrieval.evidence(sample, {"g": full})
        assert evidence[5]["g"]["similarity"] == 0.0
        assert "g" not in evidence[2]
        assert evidence[4]["g"]["negative"] < 0
        if len(refs) == 2:
            assert evidence[1]["g"]["positive"] == pytest.approx(0.5)
            assert evidence[1]["g"]["via_document_id"] == "a"
        for channels, weights in [({}, None), ({"d": dense}, {"g": 3, "d": 1})]:
            a = retrieval.fuse(n, {**channels, "g": full}, weights)
            b = retrieval.fuse(n, {**channels, "g": sparse}, weights)
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])
            if channels:
                assert b[0][2] == 1 and b[0][5] == 0.25
        order = sample[::-1]
        np.testing.assert_array_equal(
            retrieval._channel_top(order, full, n, n),
            retrieval._channel_top(order, sparse, n, n),
        )


def test_edge_only_inventory_reuse_requires_host_labels(db):
    core = engine.Engine()
    with db:
        engine.write_policy(db, "app", "home", {"revision": 1, "actions": {}})
        for i in range(4):
            core.document(
                db, "app", f"d{i}", 1, {**PUBLIC, "metadata": {"cluster": str(i)}}
            )
        mutate(core, db, [edge("d0", "d1")])

    def inventory():
        _, audit = _draw(core, db, dict(REQUEST, seed_document_ids=["d0"]))
        return audit["feed"]["inventory"]

    original = inventory()
    with db:
        mutate(core, db, [edge("d0", "d2")])
    assert inventory() == original
    with db:
        core.document(db, "app", "d1", 2, PUBLIC)
    untagged = inventory()
    assert untagged != original
    with db:
        mutate(core, db, [edge("d1", "d2")])
    assert inventory() != untagged
