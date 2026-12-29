"""The disposable benchmark must exercise graph retrieval through both loaders."""

import json
from contextlib import closing

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evals import bench
from evals.__main__ import main as evaluate
from tiny_rec import engine, store


def test_fast_graph_batches_preserve_topology_and_indexes(tmp_path):
    path = tmp_path / "fixture.db"
    store.initialize(path)
    count, degree = 2051, 6
    rng = np.random.default_rng(171)
    with closing(store.connect(path)) as db:
        bench._load_dense(db, count, 8, rng)
        indexes = "SELECT name,sql FROM sqlite_schema WHERE tbl_name='graph_edges' AND type='index'"
        original = dict(db.execute(indexes))
        stats = bench._load_graph_fast(db, count, degree, rng)
        assert stats["batch_ms"]["n"] == 2
        assert dict(db.execute(indexes)) == original
        assert db.execute("SELECT generation FROM catalogs").fetchone()[0] == count + 2
        snapshot = engine.Engine().catalog(db, "bench")
        index = snapshot.indexes[bench.GRAPH_SPACE]
        assert index.doc_count == count and not index.latent_ids
        assert (np.diff(index.indptr) == degree).all()
        assert index.w_in.max() > 100
        assert not db.execute(
            "SELECT 1 FROM graph_edges WHERE source_id=target_id OR reverse_weight!=0"
        ).fetchone()
        # A retry via the embedded API must recognize the direct SQL fingerprints.
        targets = [
            r[0]
            for r in db.execute(
                "SELECT target_id FROM graph_edges WHERE source_id='d0'"
            )
        ]
        assert "d1" in targets
        item = {
            "source_id": "d0",
            "targets": targets,
            "revision": 1,
            "reverse_weight": 0,
        }
        result = engine.Engine().edges(
            db, "bench", {"space_id": bench.GRAPH_SPACE, "edges": [item]}
        )
        assert result["unchanged"] == degree and result["applied"] == 0


@pytest.mark.parametrize("mode", ["http", "fast", "mixed", "disabled"])
def test_benchmark_cli_uses_graph_and_times_first_draw_after_update(
    mode, tmp_path, monkeypatch
):
    pytest.importorskip("psutil")
    batches = []
    post = TestClient.post

    def record(client, url, **kwargs):
        if url == "/v1/edges":
            batches.append(len(kwargs["json"]["edges"]))
        return post(client, url, **kwargs)

    monkeypatch.setattr(TestClient, "post", record)
    monkeypatch.setattr(bench, "_footprint", lambda granite: {})
    count = 4000 if mode == "fast" else 24
    path = tmp_path / "graph.json"
    args = [
        "bench",
        "--documents",
        str(count),
        "--dimensions",
        "32",
        "--requests",
        "2",
        "--limit",
        "3",
        "--ivf-min-docs",
        "256",
        "--edges-per-doc",
        "0" if mode == "disabled" else "4",
        "--output",
        str(path),
    ]
    if mode in {"fast", "mixed"}:
        args.append("--fast-load")
    if mode == "mixed":
        args.extend(["--terms", "2", "--rows", "2"])
    assert evaluate(args) == 0
    report = json.loads(path.read_text())
    assert report["integrity"] == "ok"
    if mode == "disabled":
        assert not batches
        assert "edges_per_doc" not in report["input"]
        assert "edge_refresh" not in report and "edge_indexing" not in report
        return
    assert report["input"]["edges_per_doc"] == 4
    assert batches == ([count, 10] if mode == "http" else [10])
    assert report["edge_refresh"]["ms"]["n"] == 1
    assert report["edge_indexing"]["batch_size"] == (500 if mode == "http" else 2048)
    scored = report["retrieval"]["scored"]
    assert scored["benchmark-graph-v1"] == count
    if mode == "fast":
        assert 0 < scored["benchmark-vectors-v1"] < count
    else:
        assert scored["benchmark-vectors-v1"] == count
    if mode == "mixed":
        assert scored["words"] == scored["patch"] == count


@pytest.mark.parametrize("degree", ["-1", "3"])
def test_graph_benchmark_rejects_impossible_outdegree(degree, capsys):
    pytest.importorskip("psutil")
    with pytest.raises(SystemExit) as exc:
        evaluate(["bench", "--documents", "3", "--edges-per-doc", degree])
    assert exc.value.code == 2 and "--edges-per-doc" in capsys.readouterr().err
