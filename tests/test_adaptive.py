"""Disposable service lifetimes and the same closed-window ledger used by the worker."""

import json

import pytest
from test_signals import SCOPE, audit, populate, request

from tiny_rec import adaptive, bandit, cli, engine, rollout, store, trial


def test_later_validation_and_trial_restart(tmp_path):

    path = tmp_path / "adaptive.db"
    store.initialize(path)
    with store.connect(path) as db:
        populate(db, engine.Engine(), shared=True, repeats=16, actors=25)
    adaptive.tick(path, 300)
    with store.connect(path) as db:
        stage = rollout.status(db, SCOPE)
        assert stage["active"] == 0
        assert stage["report"]["stage"] == "trial", stage
        assert stage["trials"][0]["status"] == "running"
        actor = next(
            str(i) for i in range(200) if rollout.arm(SCOPE, 1, "user:" + str(i))
        )
        body = request(actor, "first-trial")
        response = engine.Engine().recommend(db, "host", body, 320)
        assert audit(db, "first-trial")["feed"]["trial"]["arm"] == "challenger"
    store.initialize(path)
    adaptive.tick(path, 360)
    with store.connect(path) as db:
        core = engine.Engine()
        assert core.recommend(db, "host", body, 367) == response
        core.recommend(db, "host", request(actor, "second-trial"), 368)
        assert audit(db, "second-trial")["feed"]["trial"]["arm"] == "challenger"
        assert rollout.status(db, SCOPE)["trials"][0]["enrolled"] == {"challenger": 1}
        assert len(bandit.versions(db, *SCOPE)["versions"]) == 1
    adaptive.tick(path, 300 + rollout.DURATION + 100)
    with store.connect(path) as db:
        assert rollout.status(db, SCOPE)["active"] == 0
        assert rollout.status(db, SCOPE)["trials"][0]["status"] == "inconclusive"


def command(path, cmd, *extra):
    return cli.main(
        [
            cmd,
            "--db",
            str(path),
            "--app",
            "host",
            "--surface",
            "home",
            *([] if cmd == "coverage" else ["--revision", "1"]),
            *extra,
        ]
    )


@pytest.mark.parametrize(
    "current, challenger, limit, passes",
    [
        (19.79, 37.61, 38, True),
        (19.79, 38, 38, True),
        (19.79, 38.01, 38, False),
        (40, 51, 51, True),
        (40, 51.01, 51, False),
    ],
)
def test_internal_p95_budget(current, challenger, limit, passes):
    result = trial._guardrails([current, challenger], [1, 1], [0, 0])
    assert result["p95_limit_ms"] == limit
    assert result["guards"] is passes


def test_fast_challenger_still_needs_fill_and_feedback():
    assert not trial._guardrails([20, 10], [1, 0.98], [0, 0])["guards"]
    assert not trial._guardrails([20, 10], [1, 1], [0, 0.02])["guards"]


@pytest.mark.parametrize("wins", [True, False])
def test_randomized_organic_outcomes_freeze_rollback(tmp_path, wins, capsys):
    from datetime import UTC, datetime

    path = tmp_path / "trial.db"
    store.initialize(path)
    core = engine.Engine()
    with store.connect(path) as db:
        populate(db, core, shared=True, repeats=12, actors=25)
    adaptive.tick(path, 300)
    with store.connect(path) as db:
        assert rollout.running(db, SCOPE)
        for i in range(500):
            actor = f"trial-{i}"
            request_id = "trial-" + str(i)
            body = request(actor, request_id)
            core.recommend(db, "host", body, 310)
            challenger = audit(db, request_id)["feed"]["trial"]["arm"] == "challenger"
            # No token or fabricated display. The trial includes organic outcomes.
            if (challenger == wins) != (i % 11 == 0):
                batch = {
                    "actor": body["actor"],
                    "surface": "home",
                    "policy_revision": 1,
                    "events": [
                        {
                            "document_id": "image",
                            "action": "goal",
                            "status": "confirmed",
                            "occurred_at": datetime.fromtimestamp(312, UTC).isoformat(),
                            "occurrence_id": actor,
                            "occurrence_revision": 1,
                            "event_id": actor,
                        }
                    ],
                }
                assert (
                    engine.ingest(db, "host", batch, {"events", "outcomes"}, 313)[
                        "results"
                    ][0]["status"]
                    == "accepted"
                )
    assert (
        command(
            path,
            "coverage",
            "--start",
            "300",
            "--end",
            "320",
            "--all-channels-revision",
            "1",
        )
        == 0
    )
    adaptive.tick(path, 300 + rollout.DURATION + 10)
    with store.connect(path) as db:
        status = rollout.status(db, SCOPE)
        assert status["active"] == int(wins), status
        assert status["trials"][0]["status"] == ("promoted" if wins else "rejected"), (
            status
        )
        result = status["trials"][0]["result"]
        assert result["p95_limit_ms"] == max(38, result["p95_ms"][0] * 1.25 + 1)
        assert core.recommend(db, "host", body, 318)["items"]
    capsys.readouterr()
    assert command(path, "freeze") == 0
    assert json.loads(capsys.readouterr().out)["frozen"]
    assert command(path, "resume") == 0
    assert not json.loads(capsys.readouterr().out)["frozen"]
    if wins:
        assert command(path, "rollback", "--model", "vw") == 0
        capsys.readouterr()
        assert command(path, "learning-status") == 0
        state = json.loads(capsys.readouterr().out)
        assert state["frozen"] and state["active"] == 0


def test_shadow_ablation_and_retrieval_outside_dense_shortlist(tmp_path):
    from tiny_rec import signals, validation

    def row(i):
        def signal(kind, x):
            return {"kind": kind, "similarity": x, "positive": x, "negative": 0}

        return signals.Example(
            f"u{i % 31}",
            [],
            {
                "prior": 0.5,
                "signals": {
                    "topic": signal("dense", 0.5),
                    "keyword": signal("sparse", i % 2),
                    "noise": signal("multivector", 0),
                },
            },
            i % 2,
        )

    train = [row(i) for i in range(400)]
    test = [row(i) for i in range(400, 600)]
    report, pair = validation.screen(None, SCOPE, train, test, 1, 0)
    assert pair and set(report["spaces"]) == {"keyword", "topic"}, report
    blob, spec = pair
    core = engine.Engine()
    path = tmp_path / "expanded.db"
    store.initialize(path)
    with store.connect(path) as db:
        engine.write_policy(
            db,
            *SCOPE[:2],
            {
                "revision": 1,
                "actions": {"keep": {"kind": "outcome", "weight": 1}},
                "objective": {"action": "keep", "window_seconds": 5},
                "feed": {"diverse": False, "exploration": 0},
            },
        )

        def parts(target):
            return [
                {
                    "name": "a",
                    "space_id": "topic",
                    "vector": [0, 1] if target else [1, 0],
                },
                {
                    "name": "b",
                    "space_id": "keyword",
                    "type": "sparse",
                    "indices": [int(target)],
                    "values": [100],
                },
            ]

        for i in range(100):
            core.document(
                db, "host", str(i), 1, {"visibility": "public", "parts": parts(i == 99)}
            )
        body = dict(
            request("new", "cold"), seed_vectors=[parts(False)[0], parts(True)[1]]
        )
        core.recommend(db, "host", body, 500)
        assert "99" not in {r["document_id"] for r in audit(db, "cold")["candidates"]}
        adaptive._start(db, SCOPE, 501, 0, 0, {}, (blob, spec, set()))
        db.execute("UPDATE adaptive_trials SET status='promoted'")
        bandit._activate(db, SCOPE, 1)
        core.recommend(db, "host", dict(body, request_id="learned"), 505)
        learned = audit(db, "learned")
        assert learned["retrieval"]["retrieved_by_model"] >= 1
        assert (
            max(learned["candidates"], key=lambda c: c["objective_probability"])[
                "document_id"
            ]
            == "99"
        )
        assert learned["slots"][0]["document_id"] == "99"
        db.execute("UPDATE vw_versions SET model=NULL")
        core.recommend(db, "host", dict(body, request_id="error"), 507)
        assert audit(db, "error")["feed"]["model_fallback"] == "scoring_error"
        assert rollout.state(db, SCOPE)["frozen"]


def test_personal_competes_on_returning_readers_only(tmp_path):
    path = tmp_path / "personal.db"
    store.initialize(path)
    core = engine.Engine()
    with store.connect(path) as db:
        populate(db, core, actors=30, repeats=18)
        # Freeze a pooled model from the first five rounds as the incumbent.
        baseline = bandit.train(db, *SCOPE, 150, mode="signals")
        assert baseline["status"] == "trained"
        db.execute(
            "UPDATE vw_versions SET diagnostics=?",
            (store.packed(dict(baseline, automatic=True, shared_version=1)),),
        )
        bandit._activate(db, SCOPE, 1)
    adaptive.tick(path, 300)
    with store.connect(path) as db:
        status = rollout.status(db, SCOPE)
        assert status["active"] == 1 and status["report"]["stage"] == "trial", status
        assert status["report"]["personal"]["vs_shared"]["actor_bootstrap_95"][0] > 0
        core.recommend(db, "host", request("brand-new", "first"), 325)
        original = audit(db, "first")
        assert "trial" not in original["feed"]
        db.execute("UPDATE adaptive_trials SET status='promoted'")
        bandit._activate(db, SCOPE, 2)
        core.recommend(db, "host", request("brand-new", "after"), 330)
        assert audit(db, "after")["model_version"] == original["model_version"]
        assert audit(db, "after")["feed"]["reader_fallback"] == "shared"
        for i in (0, 1):
            core.recommend(db, "host", request(f"reader-{i}", f"old-{i}"), 333)
            cards = audit(db, f"old-{i}")["candidates"]
            assert max(cards, key=lambda c: c["objective_probability"])[
                "document_id"
            ] == ("image" if i else "audio")


def test_legacy_surface_versions_persist_and_authorized_shadows(tmp_path):
    path = tmp_path / "legacy.db"
    old = {"revision": 7, "actions": {}}
    with store.connect(path) as db:
        db.execute(
            "CREATE TABLE policies(app TEXT,surface TEXT,revision INTEGER,body TEXT,PRIMARY KEY(app,surface,revision))"
        )
        db.execute(
            "INSERT INTO policies VALUES ('host','home',7,?)", (store.packed(old),)
        )
    store.initialize(path)
    core = engine.Engine()
    goal = {
        "actions": {"yes": {"kind": "outcome", "weight": 1}},
        "objective": {"action": "yes", "window_seconds": 5},
    }
    with store.connect(path) as db:
        engine.write_policy(db, "host", "home", old)
        engine.write_policy(db, "host", "home", dict(goal, revision=8))
        assert not rollout.state(db, ("host", "home", 8))
        engine.write_policy(db, "host", "new", dict(goal, revision=7))
        engine.write_policy(db, "host", "new", dict(goal, revision=8))
        assert rollout.state(db, ("host", "new", 8))
        for surface, feed in [
            ("weighted", {"space_weights": {"words": 1}, "adaptive": True}),
            ("disabled", {"adaptive": False}),
            ("hybrid", {"dense_first": False}),
        ]:
            engine.write_policy(db, "host", surface, dict(goal, revision=1, feed=feed))
            assert not rollout.state(db, ("host", surface, 1))
        parts = [
            {"name": "topic", "space_id": "image", "vector": [1, 0]},
            {
                "name": "terms",
                "type": "sparse",
                "space_id": "words",
                "indices": [5],
                "values": [1],
            },
        ]
        for i in range(70):
            core.document(
                db, "host", str(i), 1, {"parts": parts, "visibility": "public"}
            )
    store.initialize(path)
    with store.connect(path) as db:
        body = dict(request("new", "old"), seed_vectors=parts, limit=70)
        core.recommend(db, "host", body, 3)
        assert audit(db, "old")["feed"]["strategy"] == "blend"
        core.recommend(db, "host", dict(body, request_id="new", surface="new"), 3)
        record = audit(db, "new")
        assert record["feed"]["strategy"] == "dense"
        assert sum("shadow_signals" in c for c in record["candidates"]) == 64
        assert {c["prior"] for c in record["candidates"]} == {1}
        engine.write_policy(
            db, "host", "home", dict(goal, revision=9, feed={"adaptive": True})
        )
        assert rollout.state(db, ("host", "home", 9))
        assert db.execute(
            "SELECT body FROM policies WHERE surface='home' AND revision=7"
        ).fetchone()[0] == store.packed(old)


def test_uninformative_labels_cannot_start_trial(tmp_path):
    from tiny_rec import signals, validation

    def example(i):
        score = {"kind": "dense", "positive": 1, "negative": 0, "similarity": 1}
        return signals.Example(
            str(i % 25), [], {"prior": 1, "signals": {"x": score}}, i % 2
        )

    rows = [example(i) for i in range(400)]
    report, challenger = validation.screen(None, SCOPE, rows[:200], rows[200:], 1, 0)
    assert challenger is None
    assert report["training_rate"]["loss_minus_signals"] <= 0


def test_multivector_can_reach_outside_dense_top_k():
    import numpy as np

    from tiny_rec import feed, retrieval, vectors

    query = np.array([[1.0, 0.0]])
    docs = []
    for i in range(200):
        block = vectors.Block("multivector", [query if i == 199 else -query])
        dense = vectors.Block("dense", [np.array([1.0, 0.0])])
        docs.append(
            {
                "id": str(i),
                "blocks": {"passage": block, "topic": dense},
                "center": {"passage": vectors.center(block), "topic": dense.rows[0]},
            }
        )
    names = {"passage": [(query, 1.0)], "topic": [(query[0], 1.0)]}
    order = np.arange(len(docs))
    channels = {
        "topic": retrieval.score(docs, list(order), "topic", names["topic"], {})
    }
    merged = retrieval.expand(
        docs,
        names,
        {},
        feed.Settings(),
        64,
        order,
        np.zeros(len(docs)),
        lambda ids, scores: ids[:64],
        order[:64],
        channels,
    )
    assert 199 in merged and len(channels["passage"].indices) < 200


def test_policy_change_cancels_pending_and_serializes_workers(tmp_path):
    path = tmp_path / "lease.db"
    store.initialize(path)
    with store.connect(path) as db:
        populate(db, engine.Engine(), actors=25, repeats=12, shared=True)
    with store.connect(path) as db:
        assert adaptive._claim(db, SCOPE, 300)
    adaptive.tick(path, 305)
    with store.connect(path) as db:
        assert not rollout.running(db, SCOPE)
    adaptive.tick(path, 3901)
    with store.connect(path) as db:
        assert rollout.running(db, SCOPE)
        with pytest.raises(ValueError, match="randomized"):
            bandit.promote(db, *SCOPE, 1)
        engine.write_policy(db, *SCOPE[:2], {"revision": 2, "actions": {}})
        assert not rollout.running(db, SCOPE)
        assert rollout.state(db, SCOPE)["frozen"]


def test_lifespan_measures_shadow_after_assignment(tmp_path, monkeypatch):
    import threading

    from fastapi.testclient import TestClient

    from tiny_rec import validation
    from tiny_rec.api import create_app

    path = tmp_path / "auto.sqlite"
    now = [100.0]
    ready = threading.Event()
    original = adaptive.tick

    def monitored(path, clock):
        original(path, clock)
        if clock >= 110:
            ready.set()

    monkeypatch.setattr(adaptive, "tick", monitored)
    monkeypatch.setattr(adaptive, "INTERVAL", 0.03)
    app = create_app(
        path,
        {"t": {"app": "host", "scopes": ["events", "catalog", "policy", "recommend"]}},
        lambda: now[0],
    )
    data = [
        {"name": "x", "space_id": "title", "vector": [1, 0]},
        {
            "name": "y",
            "space_id": "terms",
            "type": "sparse",
            "indices": [2],
            "values": [1],
        },
    ]
    with TestClient(app, headers={"Authorization": "Bearer t"}) as c:
        c.put(
            "/v1/surfaces/home/policy",
            json={
                "revision": 1,
                "actions": {"save": {"kind": "state", "key": "saved", "weight": 1}},
                "objective": {"action": "save", "window_seconds": 5},
            },
        ).raise_for_status()
        c.put(
            "/v1/documents/doc",
            json={"parts": data, "visibility": "public", "revision": 1},
        ).raise_for_status()
        body = dict(request("reader", "op"), seed_vectors=data)
        response = c.post("/v1/recommend", json=body).raise_for_status().json()
        with store.connect(path) as db:
            record = audit(db, "op")
            assert not validation.records(db, SCOPE, 110)[0]
        now[0] = 102.0
        event = {
            "event_id": "seen",
            "action": "$visible",
            "document_id": "doc",
            "impression_token": response["items"][0]["impression_token"],
            "occurred_at": "1970-01-01T00:01:41Z",
        }
        batch = {
            "events": [event],
            "actor": body["actor"],
            "policy_revision": 1,
            "surface": "home",
        }
        c.post("/v1/events", json=batch).raise_for_status()
        with store.connect(path) as db:
            assert not validation.records(db, SCOPE, 110)[0]
            db.execute("INSERT INTO coverage VALUES ('host','home',100,110)")
        now[0] = 110.0
        assert ready.wait(10)
    with store.connect(path) as db:
        assert rollout.status(db, SCOPE)["report"]["eligible"] == 1
        rows, _ = validation.records(db, SCOPE, 110)
        assert set(rows[0]["audit"]["candidates"][0]["signals"]) == {"title", "terms"}
        assert audit(db, "op") == record
        assert set(record["candidates"][0]["signals"]) == {"title"}
