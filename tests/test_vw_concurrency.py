"""Worker-local model state and deterministic concurrent recommendations."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest
from test_signals import SCOPE, audit, populate, request

from tiny_rec import bandit, engine, ranking, store


def test_worker_finishes_evicted_and_live_models_once(monkeypatch):
    finished = []

    class Workspace:
        def __init__(self, model):
            self.model = model

        def finish(self):
            finished.append(self.model)

    monkeypatch.setattr(ranking, "_serving_workspace", Workspace)

    def use_models():
        load = ranking._get_thread_workspace
        first = load(b"first")
        load(b"second")
        assert load(b"first") is first
        load(b"third")
        assert finished == [b"second"]
        assert load(b"first") is first

    with ThreadPoolExecutor(max_workers=1) as workers:
        workers.submit(use_models).result()
    assert sorted(finished) == [b"first", b"second", b"third"]


def _slate(response):
    return [(i["document_id"], i["document_revision"]) for i in response["items"]]


def _audit(db, body):
    record = audit(db, body["request_id"])
    del record["timing_ms"]
    return record


@pytest.mark.parametrize("mode", ["ccb", "signals"])
def test_concurrent_promoted_model_matches_embedded(tmp_path, monkeypatch, mode):
    path = tmp_path / "ledger.sqlite"
    store.initialize(path)
    core = engine.Engine()
    bodies = [request(f"user-{i}", f"draw-{i}") for i in range(40)]
    with closing(store.connect(path)) as db:
        with db:
            populate(db, core, repeats=2, shared=True)
            trained = bandit.train(db, *SCOPE, 150, mode=mode)
            assert trained["status"] == "trained"
            bandit.promote(db, *SCOPE, trained["version"])
            model = db.execute("SELECT model FROM vw_versions").fetchone()[0]

        # Roll back the reference draws so the workers must score the same
        # requests from scratch. Each actor has an independent history.
        expected = []
        db.execute("BEGIN IMMEDIATE")
        for body in bodies:
            slate = _slate(core.recommend(db, SCOPE[0], body, 160))
            record = _audit(db, body)
            assert record["model_version"] == hashlib.sha256(model).hexdigest()
            if mode == "signals":
                assert all("objective_probability" in c for c in record["candidates"])
            expected.append((slate, record))
        db.rollback()

    loaded = []
    ready = Barrier(6, timeout=15)
    original = ranking._serving_workspace

    def load(blob):
        workspace = original(blob)
        loaded.append(id(workspace))
        # Every worker must reach prediction before any one of them commits.
        ready.wait()
        return workspace

    monkeypatch.setattr(ranking, "_serving_workspace", load)

    def draw(body):
        return _slate(
            core.recommend_concurrent(lambda: store.connect(path), SCOPE[0], body, 160)
        )

    with ThreadPoolExecutor(max_workers=6) as workers:
        slates = list(workers.map(draw, bodies))
    assert len(loaded) == len(set(loaded)) == 6
    with closing(store.connect(path)) as db:
        actual = [(s, _audit(db, b)) for s, b in zip(slates, bodies, strict=True)]
    assert actual == expected
