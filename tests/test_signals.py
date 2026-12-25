"""Learn from real event paths with deliberately conflicting test preferences."""

import json
from datetime import UTC, datetime

import pytest

from tiny_rec import bandit, cli, engine, signals, store

SCOPE = ("host", "home", 1)
QUERY = [{"space_id": name, "vector": [1, 0]} for name in ("image", "audio")]


def request(actor, key):
    return {
        "actor": {"kind": "user", "id": actor},
        "surface": "home",
        "request_id": key,
        "eligibility": {"mode": "public"},
        "seed_vectors": QUERY,
        "limit": 2,
    }


def audit(db, key):
    return json.loads(
        db.execute("SELECT audit FROM decisions WHERE request_id=?", (key,)).fetchone()[
            0
        ]
    )


def populate(db, core, weight=1, repeats=10, *, shared=False, actors=12):
    engine.write_policy(
        db,
        *SCOPE[:2],
        {
            "revision": 1,
            "actions": {"goal": {"kind": "outcome", "weight": weight}},
            "objective": {"action": "goal", "window_seconds": 5},
            "feed": {"diverse": False, "prefer_unseen": False, "exploration": 0},
        },
    )
    # The two priors tie. The query alone gives opposite image and audio signals.
    for doc in ("image", "audio"):
        core.document(
            db,
            "host",
            doc,
            1,
            {
                "revision": 1,
                "visibility": "public",
                "parts": [
                    {
                        "name": part["space_id"],
                        **part,
                        "vector": [1, 0] if doc == part["space_id"] else [0, 1],
                    }
                    for part in QUERY
                ],
            },
        )
    db.execute("INSERT INTO coverage VALUES ('host','home',0,10000)")
    for turn in range(repeats):
        for i in range(actors):
            key = f"{turn}-{i}"
            body = request(f"reader-{i}", key)
            t = 100 + 10 * turn
            items = core.recommend(db, "host", body, t)["items"]
            events = []
            for item in items:
                doc = item["document_id"]
                data = {
                    "document_id": doc,
                    "impression_token": item["impression_token"],
                    "occurred_at": datetime.fromtimestamp(t + 1, UTC).isoformat(),
                }
                events.append(dict(data, event_id=f"v-{key}-{doc}", action="$visible"))
                if doc == ("image" if shared or i % 2 else "audio"):
                    events.append(
                        dict(
                            data,
                            event_id=key,
                            action="goal",
                            occurrence_id=key,
                            occurrence_revision=1,
                            status="confirmed",
                        )
                    )
            batch = {
                "actor": body["actor"],
                "surface": "home",
                "policy_revision": 1,
                "events": events,
            }
            results = engine.ingest(db, "host", batch, {"events", "outcomes"}, t + 2)[
                "results"
            ]
            assert all(r["status"] == "accepted" for r in results)
            # After the outcome window, clear the profile for the next decision.
            undo = dict(
                next(e for e in events if e["action"] == "goal"),
                occurred_at=datetime.fromtimestamp(t + 8, UTC).isoformat(),
                status="retracted",
                occurrence_revision=2,
                event_id="undo-" + key,
            )
            result = engine.ingest(
                db, "host", dict(batch, events=[undo]), {"events", "outcomes"}, t + 8
            )
            assert result["results"][0]["status"] == "accepted"


@pytest.mark.parametrize("weight", [1, -1])
def test_opposing_readers_train_activate_retry_and_rollback(tmp_path, weight):
    path = tmp_path / "app.sqlite"
    store.initialize(path)
    core = engine.Engine()
    with store.connect(path) as db:
        populate(db, core, weight)
        original = audit(db, "0-0")
        trained = bandit.train(db, *SCOPE, 200, mode="personal")
        assert trained["status"] == "trained"
        assert trained["mode"] == "personal"
        assert bandit.versions(db, *SCOPE)["active"] == 0
        assert bandit.promote(db, *SCOPE, trained["version"]) == 1
    with store.connect(path) as db:
        for i in range(12):
            key = f"after-{i}"
            body = request(f"reader-{i}", key)
            result = core.recommend(db, "host", body, 210)
            record = audit(db, key)
            assert {c["prior"] for c in record["candidates"]} == {0.5}
            probs = {
                c["document_id"]: c["objective_probability"]
                for c in record["candidates"]
            }
            assert (probs["image"] > probs["audio"]) == bool(i % 2)
            slot = record["slots"][0]
            best = max(probs, key=lambda doc: probs[doc] * weight)
            assert slot["probability"] == pytest.approx(
                0.925 if slot["document_id"] == best else 0.075
            )
            assert core.recommend(db, "host", body, 211) == result
        assert bandit.rollback(db, *SCOPE) == 0
        assert audit(db, "0-0") == original


def test_signal_evaluation_uses_later_decisions_and_earlier_labels_only(tmp_path):
    from evals.__main__ import main

    path = tmp_path / "logs.sqlite"
    store.initialize(path)
    with store.connect(path) as db:
        populate(db, engine.Engine())
        # A decision exactly at the split has no mature outcome there.
        assert not bandit.versions(db, *SCOPE)["versions"]
    out = tmp_path / "report.json"
    assert (
        main(
            [
                "signals",
                "--vw-mode",
                "personal",
                "--db",
                str(path),
                "--app",
                "host",
                "--surface",
                "home",
                "--revision",
                "1",
                "--train-end",
                "170",
                "--as-of",
                "200",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    info = json.loads(out.read_text())
    assert info["train"]["examples"] == 7 * 12 * 2
    assert info["train_counts"]["unseen"] == 24
    assert info["test"]["examples"] == 2 * 12 * 2
    assert set(info["without_space"]) == {"image", "audio"}
    assert info["models"]["signals"]["log_loss"] < info["models"]["prior"]["log_loss"]
    assert info["models"]["pooled"]["loss_minus_signals"] > 0
    assert info["models"]["shuffled"]["loss_minus_signals"] > 0
    assert "reader-" not in out.read_text()
    with store.connect(path) as db:
        assert bandit.versions(db, *SCOPE) == {"active": 0, "versions": []}


def test_ratings_leave_same_timestamp_out():
    from evals.ratings import _examples

    rows = [
        (1, "a", "x", 5),
        (1, "b", "x", 1),
        (1, "b", "y", 4),
        (2, "b", "x", 4),
        (2, "c", "x", 5),
        (3, "c", "y", 1),
    ]
    train, later, skipped = _examples(rows, {"x": {"art"}, "y": {"music"}}, {}, 2, 3)
    assert not train and skipped == {"training": 3}
    assert len(later) == 2
    assert "genre" in later[0].candidate["signals"]
    assert "genre" not in later[1].candidate["signals"]
    for row in later:
        assert row.candidate["signals"]["community"]["positive"] == 0.5


def test_shared_model_cli_matches_pre_save_predictions_and_respects_scope(
    tmp_path, capsys
):
    path = tmp_path / "ledger.sqlite"
    store.initialize(path)
    core = engine.Engine()
    with store.connect(path) as db:
        populate(db, core, repeats=3, shared=True)
        rows, _ = signals.examples(bandit._rewards(db, SCOPE, 135)[0], training=True)
        assert (
            bandit.train(db, *SCOPE, 104, mode="signals")["status"]
            == "insufficient_data"
        )

    command = [
        "train",
        "--app",
        "host",
        "--db",
        str(path),
        "--surface",
        "home",
        "--revision",
        "1",
        "--as-of",
        "135",
        "--model",
        "vw",
        "--vw-mode",
        "signals",
    ]
    assert cli.main(command) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["signals"]["spaces"] == {"audio": 72, "image": 72}
    assert info["version"] == 1
    with store.connect(path) as db:
        assert bandit.versions(db, *SCOPE)["active"] == 0
        bandit.promote(db, *SCOPE, 1)
        retry = request("new", "fresh")
        result = core.recommend(db, "host", retry, 150)
        record = audit(db, "fresh")
        assert all("objective_probability" not in item for item in result["items"])
        with signals.fit(rows, info["signals"]["spaces"]) as ws:
            for c in record["candidates"]:
                assert c["objective_probability"] == pytest.approx(
                    signals.predict(ws, "user:new", [], c, info["signals"]["spaces"])
                )
                assert (c["objective_probability"] > 0.5) == (
                    c["document_id"] == "image"
                )
        limited = dict(
            request("new", "limited"),
            eligibility={"mode": "allowlist", "document_ids": ["audio"]},
        )
        assert [
            r["document_id"] for r in core.recommend(db, "host", limited, 151)["items"]
        ] == ["audio"]
        unseeded = dict(request("new", "empty"), seed_vectors=[])
        core.recommend(db, "host", unseeded, 152)
        assert all(
            "objective_probability" not in c for c in audit(db, "empty")["candidates"]
        )
        # Cross-mode promotion and rollback can't rewrite a decision or its retry.
        assert bandit.train(db, *SCOPE, 155)["version"] == 2
        bandit.promote(db, *SCOPE, 2)
        assert core.recommend(db, "host", retry, 156) == result
        core.recommend(db, "host", request("new", "ccb"), 157)
        assert "signal_model" not in audit(db, "ccb")
        assert bandit.rollback(db, *SCOPE) == 1
        assert audit(db, "fresh") == record


def test_training_drops_missing_feedback_and_caps_usable_decisions():
    def row(n):
        first = {"document_id": "a", "signals": {"a": {}}, "prior": n}
        second = {"document_id": "b", "signals": {"b": {}}}
        audit = {
            "shared": [],
            "candidates": [first, second],
            "slots": [
                {"action_index": 1, "document_id": "b"},
                {"action_index": 0, "document_id": "a"},
            ],
        }
        return {
            "actor": "same",
            "audit": audit,
            "rewards": [None, -0.25 if n % 2 else 0],
        }

    records = [row(i) for i in range(25)]
    records[-1]["audit"]["candidates"][0].pop("signals")
    rows, counts = signals.examples(records, training=True)
    assert counts == {
        "actors": 1,
        "decisions": 20,
        "examples": 20,
        "missing_signals": 1,
        "actions": 10,
    }
    assert signals.shortfalls(counts) == {"actors": 9}
    assert [r.candidate["prior"] for r in rows] == list(range(4, 24))
    assert signals.support(rows) == {"a": 20}
    assert len(signals.examples(records, training=False)[0]) == 24


def test_signal_features_hide_identifiers_and_separate_absent_from_zero():
    space = "image |x untrusted"
    actor = "user:raw-name"
    zero = {"similarity": 0.0, "positive": 0.0, "negative": 0.0}
    card = {"signals": {space: zero}}
    present = signals.features(actor, [], card, {space}, personal=True)
    assert present != signals.features(actor, [], card, set(), personal=True)
    zero["negative"] = -0.5
    line = signals.features(actor, [], card, {space}, personal=True)
    assert actor not in line and space not in line and "_negative:-0.5" in line
    assert signals.features(actor, [], card, {space}) == signals.features(
        "new", [], card, {space}
    )


def test_uncovered_feedback_never_creates_negatives(tmp_path):
    from evals.signals import evaluate

    path = tmp_path / "uncovered.sqlite"
    store.initialize(path)
    with store.connect(path) as db:
        populate(db, engine.Engine(), repeats=3)
        db.execute("DELETE FROM coverage")
        before = bandit.train(db, *SCOPE, 140, mode="signals")
        assert before["status"] == "insufficient_data"
        assert before["counts"]["coverage_unknown"] == 72
        assert before["retained"]["examples"] == 0
        assert before["train_shortfalls"]["non_actions"] == 5
        db.execute("INSERT INTO coverage VALUES ('host','home',0,117)")
        report = evaluate(db, SCOPE, 117, 140)
        assert not report["train_shortfalls"]
        assert report["test_counts"]["coverage_unknown"] == 24
        assert report["status"] == "insufficient_data" and "models" not in report
        assert bandit.versions(db, *SCOPE)["versions"] == []
