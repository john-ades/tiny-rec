"""Catalog precision, compatibility and retained/peak heap regression checks."""

import tracemalloc
from contextlib import closing

import numpy as np
import pytest

from tiny_rec import cli, engine, feed, ranking, retrieval, store, vectors


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "catalog.sqlite"
    store.initialize(path)
    with closing(store.connect(path)) as connection:
        yield connection


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_self_match_prior(db, dtype):
    rng = np.random.default_rng(33)
    core = engine.Engine(vector_dtype=dtype)
    for width in (1, 2, 128, 384, 768, 1024, 1536, 3072):
        rows = [[9.0] * width, rng.normal(size=width).tolist()]
        for key, row in enumerate(rows):
            part = {"space_id": "d", "vector": row}
            body = {"visibility": "public", "parts": [part]}
            core.document(db, str(width), str(key), 1, body)
        snap = core.catalog(db, str(width))
        index = snap.indexes["d"]
        assert index.matrix.dtype == dtype
        assert index.centers is index.matrix
        assert index.center_inv_norms is index.inv_norms
        assert (index.inv_norms is None) == (dtype == "float32")
        for key, query in enumerate(vectors.unit(rows)):
            _, audit = ranking.rank(
                snap.public_docs,
                {"d": [(query, 1)]},
                [],
                {},
                {},
                2,
                13,
                decision=feed.Selection({"0": "a", "1": "b"}),
                indexes=snap.indexes,
            )
            priors = {c["document_id"]: c["prior"] for c in audit["candidates"]}
            assert priors[str(key)] == pytest.approx(1.0, abs=1e-5)


def test_hybrid_precision_and_slates(db):
    rng = np.random.default_rng(803)
    writer = engine.Engine()

    def aligned(cosine, width):
        # Random directions with a known margin between successive query scores.
        noise = rng.normal(size=width - 1)
        tail = noise * np.sqrt(1 - cosine**2) / np.linalg.norm(noise)
        return [cosine, *tail.tolist()]

    def parts(x):
        return [
            {"space_id": "d", "vector": aligned(x, 32)},
            {
                "space_id": "s",
                "type": "sparse",
                "indices": [2**40, 7, 1],
                "values": [x, 0.5, float(rng.random())],
            },
            {
                "space_id": "m",
                "type": "multivector",
                "vectors": [aligned(x, 16), aligned(-x / 2, 16), aligned(0, 16)],
            },
        ]

    for i in range(500):
        body = {
            "visibility": "public",
            "parts": parts((i + 1) / 500),
            "metadata": {"cluster": str(i % 40)},
        }
        writer.document(db, "app", str(i), 1, body, now=0)
    query = np.eye(1, 16, dtype=np.float32)[0]
    refs = {
        "d": [(np.eye(1, 32, dtype=np.float32)[0], 1)],
        "s": [({2**40: 2, 7: 1}, 1)],
        "m": [(np.stack([query, -query]), 1)],
    }

    def rank(dtype, control):
        snap = engine.Engine(vector_dtype=dtype).catalog(db, "app")
        docs = snap.public_docs
        options = feed.Settings(retrieval_mode="exact")
        selection = feed.Selection(
            feed.clusters(docs, options), options, control=control
        )
        items, audit = ranking.rank(
            docs, refs, [], {}, {}, 10, 3, decision=selection, indexes=snap.indexes
        )
        assert audit["retrieval"]["scored"] == {"d": 500, "s": 500, "m": 500}
        candidates = audit["candidates"]
        return (
            [
                (i["document_id"], s["probability"])
                for i, s in zip(items, audit["slots"], strict=True)
            ],
            {c["document_id"]: c["prior"] for c in candidates},
            {c["document_id"]: c["signals"]["s"]["raw"] for c in candidates},
        )

    for control in ("greedy", None):
        slate, priors, sparse = rank("float16", control)
        reference, expected, raw = rank("float32", control)
        assert len(slate) == 10 and slate == reference
        if control:
            assert slate == [(str(i), 1.0) for i in range(499, 489, -1)]
        else:
            assert any(p < 0.5 for _, p in slate)
        assert priors == pytest.approx(expected, abs=5e-4)
        assert sparse == pytest.approx(raw, abs=1e-6)
        for key, value in sparse.items():
            assert value == pytest.approx(2 * (int(key) + 1) / 500 + 0.5, abs=1e-6)


def test_views_partial_spaces_and_multipart_rows(db):
    core = engine.Engine()
    dense = {"space_id": "d", "vector": [1, 2]}
    sparse = {"space_id": "s", "type": "sparse", "indices": [2**62], "values": [-3]}
    multi = {"space_id": "m", "type": "multivector", "vectors": [[3, 4]]}
    parts = [
        dense,
        sparse,
        multi,
        dict(dense, vector=[-1, -2]),
        dict(sparse, indices=[7], values=[4]),
        dict(multi, vectors=[[0, 1], [-1, 0]]),
    ]
    meta = {"cluster": "news", "tags": ["en", "en", "fr"]}
    public = {"visibility": "public", "metadata": meta, "parts": parts}
    core.document(db, "app", "d2", 2, public, now=123)
    core.document(db, "app", "d0", 1, {"visibility": "public", "parts": [sparse]})
    core.document(db, "app", "d1", 1, {"parts": [dense, multi]})
    snap = core.catalog(db, "app")
    assert list(snap.docs) == ["d0", "d1", "d2"]
    assert "d2" in snap.docs and snap.docs.get("missing") is None
    assert "d2" in snap.public and "d1" not in snap.public
    assert snap.public - {"d0"} == {"d2"}
    assert snap.public & {"d1", "d2"} == {"d2"}
    assert {"d1"} | snap.public == set(snap.docs)
    assert [d["id"] for d in snap.public_docs[::-1]] == ["d2", "d0"]
    assert snap.public_docs[0]["metadata"] == {}
    assert snap.docs["d1"]["visibility"] == "restricted"
    doc = snap.docs["d2"]
    assert doc == snap.public_docs[1] and doc in snap.public_docs
    assert doc["metadata"] == meta
    # Identical metadata bytes across tenants must not share mutable lists.
    core.document(db, "other", "d2", 1, public)
    doc["metadata"]["tags"].append("new")
    assert core.catalog(db, "other").docs["d2"]["metadata"] == meta
    assert doc["metadata"] == meta
    assert doc["published"] == 123 and doc["revision"] == 2
    assert dict(doc, popularity=4)["popularity"] == 4 and "popularity" not in doc
    seg = snap.segment
    assert seg.cluster_vocab[seg.cluster_codes[2]] == "tag:news"
    assert seg.tag_postings["tags", "en"].tolist() == [2]
    assert seg.metadata_blobs[:2] == (None, None)
    assert not seg.public_rows.flags.writeable
    assert "d" not in snap.public_docs[0]["blocks"]
    assert set(snap.public_docs[0]["center"]) == {"s"}
    for name, block in vectors.parse(parts).items():
        index = snap.indexes[name]
        assert index.doc_count == 2 and index.pos_of(2) == 1
        for actual, expected in zip(doc["blocks"][name].rows, block.rows, strict=True):
            assert actual == pytest.approx(expected, abs=5e-4)
        assert doc["center"][name] == pytest.approx(vectors.center(block), abs=5e-4)
    # Unmatched parts contribute zero, even if every matching term is negative.
    signal = retrieval.score(
        snap.public_docs, [0, 1], "s", [({2**62: 2.0}, 1)], snap.indexes
    )
    assert signal.raw.tolist() == [-6, 0]
    assert snap.indexes["m"].uniform_length == 0
    assert not snap.indexes["s"].post_values.flags.writeable
    # Scoped callers can pass a reordered list of documents. Use the best part
    # within each document, including for variable-length token matrices.
    docs = [dict(doc, popularity=4), snap.docs["d1"]]
    for space, query, raw in [
        ("d", vectors.unit([[-1, -2]])[0], [1, -1]),
        ("m", vectors.unit([[0, 1], [-1, 0]]), [2, 0.2]),
    ]:
        signal = retrieval.score(docs, [0, 1], space, [(query, 1)], snap.indexes)
        assert signal.raw == pytest.approx(raw, abs=5e-4)


def test_standalone_indexes_match_raw_reordered_subset():
    docs: dict[str, dict] = {}
    for i in range(4):
        row = vectors.unit([[i, 1]])
        blocks = {
            "d": vectors.Block("dense", [row[0]]),
            "m": vectors.Block("multivector", [row]),
        }
        if i != 1:
            blocks["s"] = vectors.Block("sparse", [{42: i + 1.0, 2: -1.0}])
        docs[str(i)] = {"id": str(i), "blocks": blocks}
    spaces = {"d": ("dense", 2), "m": ("multivector", 2), "s": ("sparse", 0)}
    indexes = retrieval.build_indexes(docs, spaces)
    subset = [docs["3"], docs["1"], docs["0"]]
    for space, block in docs["2"]["blocks"].items():
        indices = [i for i, d in enumerate(subset) if space in d["blocks"]]
        refs = [(block.rows[0], 1)]
        raw = retrieval.score(subset, indices, space, refs, None)
        indexed = retrieval.score(subset, indices, space, refs, indexes)
        assert indexed.raw == pytest.approx(raw.raw, abs=1e-6)
        assert indexed.score == pytest.approx(raw.score, abs=1e-6)


def test_both_passes_use_one_snapshot(db, tmp_path):
    core = engine.Engine()
    first = {"parts": [{"space_id": "d", "vector": [1, 0]}]}
    second = {"parts": [{"space_id": "d", "vector": [0, 1]}]}
    core.document(db, "app", "a", 1, first)
    db.commit()

    # A WAL writer replaces the vector between sizing and copying its bytes.
    with closing(store.connect(tmp_path / "catalog.sqlite")) as writer:

        def update_on_second_pass(sql):
            if sql.startswith("SELECT vectors,vector_layout"):
                core.document(writer, "app", "a", 2, second)
                writer.commit()

        db.set_trace_callback(update_on_second_pass)
        try:
            old = core.catalog(db, "app")
        finally:
            db.set_trace_callback(None)
    assert not db.in_transaction
    new = core.catalog(db, "app")
    assert (old.generation, new.generation) == (1, 2)
    np.testing.assert_array_equal(old.docs["a"]["center"]["d"], [1, 0])
    np.testing.assert_array_equal(new.docs["a"]["center"]["d"], [0, 1])
    assert new is core.catalog(db, "app")
    # An embedded caller retains control of their own transaction.
    db.execute("BEGIN")
    core.document(db, "app", "a", 3, None)
    assert not core.catalog(db, "app").docs
    db.rollback()
    assert core.catalog(db, "app").docs["a"]["revision"] == 2


def test_inventory_respects_matrix_precision(db):
    half = engine.Engine()
    for doc, vector in [("a", [1, 0]), ("b", [0.75, np.sqrt(1 - 0.75**2)])]:
        half.document(
            db,
            "app",
            doc,
            1,
            {"visibility": "public", "parts": [{"space_id": "d", "vector": vector}]},
        )
    before = db.execute(
        "SELECT vectors,vector_layout FROM documents ORDER BY id"
    ).fetchall()
    # The quantized cosine is ~0.74991. A group from one precision must never
    # determine a decision made in the other precision, even after a restart.
    options = feed.Settings(similarity=0.74995)
    for core, expected in [(half, 2), (engine.Engine(vector_dtype="float32"), 1)]:
        snap = core.catalog(db, "app")
        assert snap.public_digest == store.digest(
            ["__public__", "app", snap.generation]
        )
        _, groups = feed.inventory(
            db,
            "app",
            snap.public_docs,
            snap.generation,
            options,
            core.groups,
            snap.public_digest,
        )
        assert len(set(groups.values())) == expected
    assert (
        before
        == db.execute(
            "SELECT vectors,vector_layout FROM documents ORDER BY id"
        ).fetchall()
    )


@pytest.mark.parametrize(
    "count,hybrid,limit", [(20_000, False, 24), (10_000, True, 32)]
)
def test_catalog_heap_mib(db, count, hybrid, limit):
    parts = [{"space_id": "d", "vector": [9.0] * 384}]
    if hybrid:
        parts.extend(
            [
                {
                    "space_id": "s",
                    "type": "sparse",
                    "indices": list(range(25)),
                    "values": [1] * 25,
                },
                {"space_id": "m", "type": "multivector", "vectors": [[1] * 64] * 8},
            ]
        )
    core = engine.Engine()
    body = {"visibility": "public", "parts": parts}
    core.document(db, "app", "d0", 1, body)
    # Clone one encoded record so insertion costs stay outside the measured loader.
    db.executemany(
        """INSERT INTO documents (app,id,revision,fingerprint,body,vectors,length,vector_layout)
           SELECT app,?,revision,fingerprint,body,vectors,length,vector_layout
           FROM documents WHERE app='app' AND id='d0'""",
        ((f"d{i}",) for i in range(1, count)),
    )
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        baseline = tracemalloc.get_traced_memory()[0]
        # Keep only the engine cache alive between loads, under the same trace.
        assert len(core.catalog(db, "app").docs) == count
        if not hybrid:
            core.document(db, "app", "d0", 2, body)
            # Keep exercising the full reload budget even with incremental refresh.
            db.execute("DELETE FROM catalog_changes WHERE app='app'")
            tracemalloc.reset_peak()
            assert core.catalog(db, "app").docs["d0"]["revision"] == 2
        current, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    assert (current - baseline) / 2**20 <= limit
    if not hybrid:
        assert (peak - baseline) / 2**20 <= 30
    snap = core.catalog(db, "app")
    assert not snap.indexes["d"].matrix.flags.writeable
    if hybrid:
        index = snap.indexes["m"]
        assert index.uniform_length == 8
        assert index.tokens.dtype == np.float16
        assert index.tokens.flags.owndata and not index.tokens.flags.writeable
    else:
        # Cross two full 8192-row tiles and the final partial tile.
        refs = [(vectors.unit([[9] * 384])[0], 1)]
        signal = retrieval.score(
            snap.public_docs, np.arange(count), "d", refs, snap.indexes
        )
        np.testing.assert_allclose(signal.raw, 1, atol=1e-5)


@pytest.mark.parametrize("invalid", ["int8", "float64", None])
def test_invalid_vector_dtype(invalid):
    with pytest.raises(ValueError, match="vector_dtype"):
        engine.Engine(vector_dtype=invalid)


def test_vector_dtype_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--help"])
    assert exc.value.code == 0
    assert "--vector-dtype {float16,float32}" in capsys.readouterr().out


def test_serve_passes_precision_to_engine(monkeypatch, tmp_path):
    created = []
    constructor = engine.Engine

    def capture(**kwargs):
        core = constructor(**kwargs)
        created.append(core.vector_dtype)
        return core

    monkeypatch.setattr(engine, "Engine", capture)
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: None)
    monkeypatch.setenv(
        "TINY_REC_CREDENTIALS", '{"k":{"app":"demo","scopes":["catalog"]}}'
    )
    args = ["serve", "--db", str(tmp_path / "test.db")]
    assert cli.main(args) == 0
    assert cli.main([*args, "--vector-dtype", "float32"]) == 0
    assert created == ["float16", "float32"]
