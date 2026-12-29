"""A missing representation and an unprobed IVF list have different meanings."""

from contextlib import closing

import numpy as np
import pytest

from tiny_rec import engine, feed, retrieval, store, vectors

COUNT = 4000


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    path = tmp_path_factory.mktemp("hybrid") / "ivf.sqlite"
    store.initialize(path)
    bank = vectors.unit(np.random.default_rng(7).normal(size=(COUNT, 12)))

    axes = np.eye(2, dtype=np.float32)

    def rows():
        for i, vector in enumerate(bank):
            topic = axes[0] if i < 2400 else axes[1]
            yield (
                f"d{i:04}",
                *vectors.encode(
                    {
                        "dense": vectors.Block("dense", [vector]),
                        "terms": vectors.Block("sparse", [{i: 9.0}]),
                        "tokens": vectors.Block("multivector", [axes[1:]]),
                        "topics": vectors.Block("dense", [topic]),
                    }
                ),
            )
        yield (
            "late-only",
            *vectors.encode({"tokens": vectors.Block("multivector", [axes[:1]])}),
        )

    with closing(store.connect(path)) as db:
        with db:
            db.execute("INSERT INTO catalogs VALUES ('app',1)")
            db.executemany(
                """INSERT INTO documents(app,id,revision,body,vectors,vector_layout,length)
                   VALUES ('app',?,1,'{"visibility":"public"}',?,?,0)""",
                rows(),
            )
        return engine.Engine(ivf_min_docs=256).catalog(db, "app"), bank


def _rank(snapshot, refs, *, weights=None, mode="cascade", reuse=None):
    docs = snapshot.public_docs
    return retrieval.rank_scores(
        docs,
        refs,
        snapshot.indexes,
        feed.Settings(retrieval_mode=mode, space_weights=weights),
        64,
        np.arange(len(docs)),
        np.zeros(len(docs)),
        lambda ids, scores: retrieval._top_k_stable(ids, scores[ids], 64),
        reuse=reuse,
    )


@pytest.mark.parametrize("weight", [-1.0, 1.0])
@pytest.mark.parametrize("reuse", [False, True])
def test_sparse_hit_keeps_dense_evidence_and_weight(catalog, weight, reuse):
    snapshot, bank = catalog
    refs = {"dense": [(bank[0], weight)]}
    _, _, solo = _rank(snapshot, refs)
    skipped = np.setdiff1d(np.arange(COUNT), solo["dense"].indices)
    assert len(skipped)
    # Give a document just outside the dense probes an overwhelming sparse
    # match. Its 1% channel must never become 100% of the fused score.
    row = int(skipped[np.argmax(bank[skipped] @ bank[0])])
    refs["terms"] = [({row: 5.0}, 1.0)]
    weights = {"dense": 99.0, "terms": 1.0}
    expected, _, _ = _rank(snapshot, refs, weights=weights, mode="exact")
    scores, candidates, signals = _rank(
        snapshot, refs, weights=weights, reuse=solo if reuse else None
    )
    assert row in candidates
    evidence = retrieval.evidence([row], signals)[row]
    assert evidence.keys() == {"dense", "terms"}
    assert scores[row] == pytest.approx(expected[row], abs=2e-6)
    if weight < 0:
        assert scores[row] < 0 and evidence["dense"]["negative"] < 0


def test_maxsim_only_row_is_admitted_without_admitting_unprobed_rows(catalog):
    snapshot, bank = catalog
    refs = {
        "dense": [(bank[0], 1.0)],
        "tokens": [(np.array([[1.0, 0.0]], np.float32), 1.0)],
    }
    scores, candidates, signals = _rank(snapshot, refs)
    dense = signals["dense"].indices
    late = signals["tokens"].indices
    assert len(dense) < COUNT
    assert len(late) < len(dense)
    assert set(late) == set(candidates)
    # The last row is the sole genuinely missing dense representation.
    assert set(candidates) - set(dense) == {COUNT}
    assert scores[COUNT] == 1.0
    assert retrieval.evidence([COUNT], signals)[COUNT].keys() == {"tokens"}


def test_duplicate_centroids_do_not_steal_negative_probes(catalog):
    snapshot, _ = catalog
    # Only two lists are populated. Empty lists can have identical centroids
    # and consume every nearest probe even while the reserve meets its target.
    refs = {"topics": [(np.array([0.0, 1.0], np.float32), -1.0)]}
    scores, _, signals = _rank(snapshot, refs)
    np.testing.assert_array_equal(signals["topics"].indices, np.arange(COUNT))
    np.testing.assert_array_equal(scores[2400:COUNT], -1.0)


@pytest.fixture(scope="module", params=[COUNT, 250_000])
def graph_catalog(tmp_path_factory, request):
    """Choose the bridge's endpoint from outside the actual IVF probes."""
    n = request.param
    path = tmp_path_factory.mktemp("graph-ivf") / "catalog.sqlite"
    store.initialize(path)
    core = engine.Engine(ivf_min_docs=256)
    matrix = np.random.default_rng(319).normal(size=(n, 12))
    if n == COUNT:
        # Give the smaller case a nonzero cone baseline. Its calibration
        # sketch covers every row, so the penalty must still match exact.
        matrix[:, 0] += 2.8
    bank = vectors.unit(matrix)
    refs = {"dense": [(bank[0], -1.0)]}
    layout = store.packed([["dense", "dense", 12, [1]]])
    with closing(store.connect(path)) as db:
        with db:
            db.execute("INSERT INTO catalogs VALUES ('app',1)")
            db.execute("INSERT INTO embedding_spaces VALUES ('app','graph','graph',0)")
            db.executemany(
                """INSERT INTO documents(app,id,revision,body,vectors,vector_layout,length)
                   VALUES ('app',?,1,'{"visibility":"public","graph_spaces":["graph"]}',?,?,0)""",
                (
                    (f"d{i:06}", memoryview(vector), layout)
                    for i, vector in enumerate(bank)
                ),
            )
        base = core.catalog(db, "app")
        _, _, solo = _rank(base, refs)
        skipped = np.flatnonzero(solo["dense"].skipped)
        row = int(skipped[np.argmax(bank[skipped] @ bank[0])])
        # The graph-only seed and bridge are both latent. The first movie
        # is also reached, to exercise de-duplication inside the probed lists.
        with db:
            core.edges(
                db,
                "app",
                {
                    "space_id": "graph",
                    "edges": [
                        {
                            "source_id": a,
                            "target_id": b,
                            "revision": 1,
                            "reverse_weight": 0,
                        }
                        for a, b in [
                            ("seed", "bridge"),
                            ("bridge", f"d{row:06}"),
                            ("bridge", "d000000"),
                            ("dislike", "d000013"),
                        ]
                    ],
                },
            )
        warm = core.catalog(db, "app")
        assert warm.base is base.base
        yield warm, db, row, refs | {"graph": [(("vertex", "seed"), 1.0)]}, solo


def test_graph_reached_rows_get_dense_cosine_and_dislike(graph_catalog):
    snapshot, _, target, refs, solo = graph_catalog
    expected, _, exact = _rank(snapshot, refs, mode="exact")
    target_signals = retrieval.evidence([target], exact)[target]
    assert target_signals["dense"]["negative"] < 0
    for reuse in (None, solo):
        scores, candidates, channels = _rank(snapshot, refs, reuse=reuse)
        dense = channels["dense"]
        assert dense.skipped is not None and dense.skipped.any()
        assert target in candidates and not dense.skipped[target]
        assert len(dense.indices) == len(solo["dense"].indices) + 1
        assert scores[target] == pytest.approx(expected[target], abs=2e-6)
        got = retrieval.evidence([target], channels)[target]
        for field in ("raw", "similarity", "negative"):
            assert got["dense"][field] == pytest.approx(
                target_signals["dense"][field], abs=2e-6
            )
        assert got["graph"]["via_document_id"] == "bridge"
        assert not dense.skipped[candidates].any()


def test_adaptive_graph_keeps_ivf_and_reuses_walk(graph_catalog, monkeypatch):
    from tiny_rec import ranking, signals

    snapshot, db, target, refs, _ = graph_catalog
    docs = snapshot.public_docs
    spaces = {"dense": 60, "graph": 60}
    training = [
        signals.Example(
            "reader",
            [],
            {
                "signals": {
                    "graph": {"similarity": label, "positive": label, "negative": 0.0}
                }
            },
            label,
        )
        for label in (0, 1) * 30
    ]
    with signals.fit(training, spaces) as ws:
        model = ranking._save(ws)
    meta = {
        "spaces": spaces,
        "schema": signals.SCHEMA,
        "personal": False,
        "weight": 1,
        "base_rate": 0.5,
    }
    walk = retrieval.graph_walk.walk
    calls = []

    def count(*args, positive):
        calls.append(positive)
        return walk(*args, positive=positive)

    monkeypatch.setattr(retrieval.graph_walk, "walk", count)
    decision = feed.Selection(
        snapshot.base.id_to_row,
        feed.Settings(diverse=False, space_weights={"dense": 1}),
    )

    def draw(catalog):
        return ranking.rank(
            catalog.public_docs,
            {"dense": refs["dense"]},
            [],
            {},
            {},
            5,
            128,
            model,
            decision=decision,
            indexes=catalog.indexes,
            signal_model=meta,
            actor="reader",
            adaptive_refs=refs,
        )

    slate, audit = draw(snapshot)
    assert calls == [True, False]
    assert audit["retrieval"]["scored"]["graph"] == len(docs)
    assert audit["retrieval"]["scored"]["dense"] < len(docs)
    card = next(c for c in audit["candidates"] if c["document_id"] == f"d{target:06}")
    assert card["via_document_id"] == "bridge"
    assert card["prior"] == card["signals"]["dense"]["negative"] < 0
    assert "objective_probability" in card
    assert (slate, audit) == draw(engine.Engine(ivf_min_docs=256).catalog(db, "app"))


def test_hybrid_ivf_parity_after_vertex_promotion_and_vector_change(tmp_path):
    path = tmp_path / "changes.sqlite"
    store.initialize(path)
    core = engine.Engine(ivf_min_docs=256)
    bank = vectors.unit(np.random.default_rng(988).normal(size=(COUNT, 8)))
    refs = {"dense": [(bank[0], 1)], "g": [(("vertex", "seed"), 1)]}
    with closing(store.connect(path)) as db:
        with db:
            db.execute("INSERT INTO catalogs VALUES ('app',1)")
            layout = store.packed([["dense", "dense", 8, [1]]])
            db.executemany(
                """INSERT INTO documents(app,id,revision,body,vectors,vector_layout,length)
                   VALUES ('app',?,1,'{"visibility":"public","graph_spaces":["g"]}',?,?,0)""",
                ((f"d{i:04}", memoryview(v), layout) for i, v in enumerate(bank)),
            )
            core.edges(
                db,
                "app",
                {
                    "space_id": "g",
                    "edges": [
                        {
                            "source_id": "seed",
                            "target_id": "d0010-bridge",
                            "revision": 1,
                        },
                        {
                            "source_id": "d0010-bridge",
                            "target_id": "d0289",
                            "revision": 1,
                        },
                    ],
                },
            )
        initial = core.catalog(db, "app")

        def check_parity():
            warm = core.catalog(db, "app")
            cold = engine.Engine(ivf_min_docs=256).catalog(db, "app")
            scores, candidates, channels = _rank(warm, refs)
            expected, probed, reference = _rank(cold, refs)
            assert len(candidates) < COUNT
            np.testing.assert_array_equal(candidates, probed)
            np.testing.assert_allclose(scores, expected, atol=1e-6)
            pos = warm.public_docs.positions(["d0010-bridge", "d0289"])
            got = retrieval.evidence(pos, channels)
            assert got[pos[0]].keys() == {"g"}
            assert got[pos[1]]["g"]["via_document_id"] == "d0010-bridge"
            assert got == retrieval.evidence(pos, reference)
            return warm

        with db:
            core.document(
                db,
                "app",
                "d0010-bridge",
                1,
                {
                    "visibility": "public",
                    "parts": [{"type": "graph", "space_id": "g", "edges": []}],
                },
            )
        assert check_parity().base is initial.base
        # The insertion shifts the deterministic training sample. A reader
        # retaining the old centroids would propose a different set of rows.
        with db:
            core.document(
                db,
                "app",
                "a",
                1,
                {
                    "visibility": "public",
                    "parts": [{"space_id": "dense", "vector": bank[1].tolist()}],
                },
            )
        check_parity()
