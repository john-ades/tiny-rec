"""Trial assignment must be safe to plan on a read-only WAL snapshot."""

import zlib
from contextlib import closing
from functools import partial

import pytest

from tiny_rec import bandit, engine, learning, rollout, store

SCOPE = ("app", "home", 1)
CHALLENGER = next(
    f"user:{i}" for i in range(1000) if rollout.arm(SCOPE, 1, f"user:{i}")
)


@pytest.fixture
def trial_db(tmp_path):
    path = tmp_path / "trial.sqlite"
    store.initialize(path)
    with closing(store.connect(path)) as db:
        with db:
            db.execute(
                "INSERT INTO adaptive_state(app,surface,policy_revision) VALUES (?,?,?)",
                SCOPE,
            )
            db.execute(
                """INSERT INTO adaptive_trials
                   (app,surface,policy_revision,version,parent,logistic,started,ends,horizon,status)
                   VALUES (?,?,?,1,0,0,10,100,5,'running')""",
                SCOPE,
            )
            db.execute(
                "INSERT INTO vw_versions VALUES (?,?,?,1,?,'{}',10)",
                (*SCOPE, b"test-model"),
            )
        yield db, path


def _plan(db, now=20):
    info = {}
    with db:
        db.execute("BEGIN")
        model, ops = rollout.plan_choice(db, SCOPE, CHALLENGER, now, "dense", info)
    assert model["version"] == 1
    assert info["trial"] == {"version": 1, "arm": "challenger"}
    return ops


@pytest.mark.parametrize("reverse", [False, True])
def test_enrollment_commits_in_either_order(trial_db, reverse):
    db, path = trial_db
    with closing(store.connect(path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        db.execute("PRAGMA query_only=ON")
        plans = [_plan(db, now) for now in (20, 21)]
        assert not db.execute("SELECT 1 FROM adaptive_actors").fetchone()
        assert plans[0] == [("enroll", (*SCOPE, 1, CHALLENGER, 20, 1))]
        if reverse:
            plans.reverse()
        for ops in plans:
            with writer:
                if not writer.in_transaction:
                    writer.execute("BEGIN IMMEDIATE")
                assert rollout.apply_choice(writer, SCOPE, ops)
        assert _plan(db, 101) == []  # still assigned in the follow-up window
        rows = list(db.execute("SELECT actor,enrolled,treatment FROM adaptive_actors"))
        assert [tuple(row) for row in rows] == [(CHALLENGER, 20, 1)]


@pytest.mark.parametrize("change", ["cancel", "replace", "vw", "logistic", "reader"])
def test_stale_enrollment_has_no_side_effects(trial_db, change):
    db, _ = trial_db
    ops = _plan(db)
    with db:
        db.execute("BEGIN IMMEDIATE")
        if change == "cancel":
            rollout.freeze(db, SCOPE)
        elif change == "replace":
            db.execute("UPDATE adaptive_trials SET version=2")
        elif change == "vw":
            bandit._activate(db, SCOPE, 2)
        elif change == "logistic":
            learning._activate(db, SCOPE, 1)
        else:
            db.execute("INSERT INTO personal_readers VALUES (?,?,?,1,'other')", SCOPE)
        before = db.total_changes
        assert not rollout.apply_choice(db, SCOPE, ops)
        assert db.total_changes == before


def test_freeze_is_deferred_and_revalidated(trial_db):
    db, _ = trial_db
    with db:
        learning._activate(db, SCOPE, 1)
    db.execute("PRAGMA query_only=ON")
    with db:
        db.execute("BEGIN")
        active, ops = rollout.plan_choice(db, SCOPE, CHALLENGER, 20, "dense", {})
    assert active is None and ops == [("freeze", "incumbent_changed")]
    assert rollout.running(db, SCOPE)
    assert not rollout.state(db, SCOPE)["frozen"]
    db.execute("PRAGMA query_only=OFF")
    with db:
        db.execute("BEGIN IMMEDIATE")
        learning._activate(db, SCOPE, 0)
        assert not rollout.apply_choice(db, SCOPE, ops)
        assert rollout.running(db, SCOPE)
        learning._activate(db, SCOPE, 1)
        assert rollout.apply_choice(db, SCOPE, ops)
        assert not rollout.running(db, SCOPE)
        assert rollout.state(db, SCOPE)["frozen"]


def test_unavailable_challenger_does_not_write_until_recovery(trial_db):
    db, _ = trial_db
    with db:
        db.execute("UPDATE vw_versions SET model=NULL")
    ops, info = [], {}
    with db, pytest.raises(ValueError, match="Unavailable VW model"):
        db.execute("BEGIN")
        rollout.plan_choice(db, SCOPE, CHALLENGER, 20, "dense", info, pending_ops=ops)
    assert not db.execute("SELECT 1 FROM adaptive_actors").fetchone()
    with db:
        db.execute("BEGIN IMMEDIATE")
        assert rollout.apply_choice(db, SCOPE, ops)
        rollout.recover(db, SCOPE, info)
    assert rollout.state(db, SCOPE)["frozen"]
    assert not rollout.running(db, SCOPE)
    assert db.execute("SELECT actor FROM adaptive_actors").fetchone()[0] == CHALLENGER


def test_embedded_choice_participates_in_caller_transaction(trial_db):
    db, _ = trial_db
    db.execute("BEGIN IMMEDIATE")
    active = rollout.choose(db, SCOPE, CHALLENGER, 20, "dense", {})
    assert active["version"] == 1
    assert db.execute("SELECT COUNT(*) FROM adaptive_actors").fetchone()[0] == 1
    db.rollback()
    assert not db.execute("SELECT 1 FROM adaptive_actors").fetchone()


@pytest.mark.parametrize(
    "created,strategy,allowed",
    [
        (100, "dense", False),
        (104, "dense", False),
        (104.01, "dense", True),
        (99.5, "dense", False),
        (101, "cold", True),
    ],
)
def test_late_enrollment_rechecks_compressed_decisions(
    trial_db, created, strategy, allowed
):
    db, _ = trial_db
    ops = _plan(db, 99)
    raw = store.packed({"feed": {"strategy": strategy}})
    with db:
        db.execute(
            """INSERT INTO decisions(app,surface,policy_revision,actor,request_id,created,audit)
               VALUES (?,?,?,?,'later',?,?)""",
            (*SCOPE, CHALLENGER, created, zlib.compress(raw.encode())),
        )
    with db:
        db.execute("BEGIN IMMEDIATE")
        assert rollout.apply_choice(db, SCOPE, ops) is allowed
        if not allowed:
            info = {}
            assert rollout.plan_choice(db, SCOPE, CHALLENGER, 99, "dense", info) == (
                None,
                [],
            )
            assert "trial" not in info
            assert not db.execute("SELECT 1 FROM adaptive_actors").fetchone()


def test_post_deadline_request_commits_first(trial_db, monkeypatch):
    db, path = trial_db
    core = engine.Engine()
    connect = partial(store.connect, path)
    reader = next(str(i) for i in range(1000) if not rollout.arm(SCOPE, 1, f"user:{i}"))
    request = {
        "actor": {"kind": "user", "id": reader},
        "surface": "home",
        "limit": 1,
        "eligibility": {"mode": "public"},
        "seed_document_ids": ["a"],
    }
    with db:
        engine.write_policy(db, "app", "home", {"revision": 1, "actions": {}})
        core.document(
            db,
            "app",
            "a",
            1,
            {"visibility": "public", "parts": [{"space_id": "d", "vector": [1, 0]}]},
        )
        # Keep the first-feed watermark unchanged during both racing draws.
        core.recommend(db, "app", dict(request, request_id="warm"), 1)
    draw = core._compute_recommend
    calls = []

    def interleave(state):
        calls.append(state.now)
        if len(calls) == 1:
            assert state.operations[0][0] == "enroll"
            core.recommend_concurrent(
                connect, "app", dict(request, request_id="later"), 100.01
            )
        return draw(state)

    monkeypatch.setattr(core, "_compute_recommend", interleave)
    response = core.recommend_concurrent(
        connect, "app", dict(request, request_id="early"), 99.99
    )
    assert response["items"][0]["document_id"] == "a"
    assert calls == [99.99, 100.01, 99.99]
    assert not db.execute("SELECT 1 FROM adaptive_actors").fetchone()
    feeds = [
        store.loads(raw)["feed"] for (raw,) in db.execute("SELECT audit FROM decisions")
    ]
    assert len(feeds) == 3
    assert all(info["strategy"] == "dense" and "trial" not in info for info in feeds)
