"""IVF configuration and the disposable benchmark's two publishing paths."""

import json
from contextlib import closing

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evals import bench
from evals.__main__ import main as evaluate
from tiny_rec import cli, engine, store, vectors
from tiny_rec.api import create_app

CREDENTIALS = {"token": {"app": "example", "scopes": ["recommend"]}}


def test_serve_forwards_threshold_and_vector_dtype(tmp_path, monkeypatch):
    created = []
    constructor = engine.Engine

    def capture(**kwargs):
        core = constructor(**kwargs)
        created.append((core.ivf_min_docs, core.vector_dtype))
        return core

    monkeypatch.setattr(engine, "Engine", capture)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)
    monkeypatch.setenv("TINY_REC_CREDENTIALS", json.dumps(CREDENTIALS))
    args = ["serve", "--db", str(tmp_path / "app.sqlite")]
    assert cli.main(args) == 0
    assert cli.main([*args, "--ivf-min-docs", "256", "--vector-dtype", "float32"]) == 0
    assert created == [(150_000, "float16"), (256, "float32")]


@pytest.mark.parametrize("value", ["0", "-4", "3.5"])
def test_cli_rejects_invalid_threshold(value, capsys):
    for run, command in ((cli.main, "serve"), (evaluate, "bench")):
        with pytest.raises(SystemExit) as exc:
            run([command, "--ivf-min-docs", value])
        assert exc.value.code == 2
        assert "--ivf-min-docs" in capsys.readouterr().err


def test_app_rejects_invalid_threshold_before_creating_db(tmp_path):
    path = tmp_path / "invalid.sqlite"
    with pytest.raises(ValueError, match="ivf_min_docs"):
        create_app(path, CREDENTIALS, ivf_min_docs=False)
    assert not path.exists()


def test_fast_dense_batches_match_http_vector_generation(tmp_path):
    path = tmp_path / "bench.sqlite"
    store.initialize(path)
    count, width = 2051, 17
    with closing(store.connect(path)) as db:
        stats = bench._load_dense(db, count, width, np.random.default_rng(171))
        assert stats["batch_ms"]["n"] == 2
        assert stats["per_second"] * stats["wall_s"] == pytest.approx(count)
        assert db.execute("SELECT count(*) FROM published").fetchone()[0] == count
        snapshot = engine.Engine(vector_dtype="float32").catalog(db, "bench")
        assert len(snapshot.public) == count
        generator = np.random.default_rng(171)
        for i in range(count):
            original = generator.normal(size=width)
            if i in {0, 1, 2047, 2048, count - 1}:
                doc = snapshot.docs[f"d{i}"]
                np.testing.assert_array_equal(
                    doc["center"]["benchmark-vectors-v1"], vectors.unit([original])[0]
                )
                assert doc["metadata"]["cluster"] and doc["published"] is not None


@pytest.mark.parametrize("mode", ["http", "fast", "mixed"])
def test_benchmark_publishes_and_records_actual_retrieval(mode, tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    puts = []
    put = TestClient.put

    def counted(client, url, **kwargs):
        if url.startswith("/v1/documents/"):
            puts.append(url)
        return put(client, url, **kwargs)

    monkeypatch.setattr(TestClient, "put", counted)
    monkeypatch.setattr(bench, "_footprint", lambda granite: {})
    path = tmp_path / "report.json"
    args = [
        "bench",
        "--documents",
        "24",
        "--requests",
        "2",
        "--limit",
        "3",
        "--dimensions",
        "16",
        "--output",
        str(path),
    ]
    if mode != "http":
        args.extend(["--ivf-min-docs", "256", "--fast-load"])
    if mode == "mixed":
        args.extend(["--terms", "3", "--rows", "2", "--retrieval-mode", "exact"])
    assert evaluate(args) == 0
    report = json.loads(path.read_text())
    assert report["integrity"] == "ok"
    assert report["input"]["fast_load"] == (mode != "http")
    assert report["input"]["ivf_min_docs"] == (150_000 if mode == "http" else 256)
    assert report["events"]["ms"]["n"] == report["returning"]["ms"]["n"] == 2
    if mode == "http":
        assert len(puts) == 24 and not report["input"]["seeded"]
        assert report["indexing"]["ms"]["n"] == 24
    else:
        assert not puts
        assert report["input"]["host_groups"] and report["input"]["seeded"]
        assert report["indexing"]["batch_ms"]["n"] == 1
        scored = report["retrieval"]["scored"]
        assert scored["benchmark-vectors-v1"] == 24
        if mode == "mixed":
            assert scored["words"] == scored["patch"] == 24
