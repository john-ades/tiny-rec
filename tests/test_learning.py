import json
import math
import sqlite3

import numpy as np
import pytest

from tiny_rec import learning

SCOPE = ("reader", "home", 1)
POLICY = {
    "revision": 1,
    "actions": {
        "open": {"kind": "observation", "weight": 0.1, "reducer": "presence"},
        "progress": {
            "kind": "observation",
            "weight": 0.1,
            "reducer": "maximum",
            "saturates_at": 1,
        },
        "detail": {
            "kind": "observation",
            "weight": 0.1,
            "reducer": "maximum",
            "saturates_at": 1,
        },
        "save": {"kind": "state", "key": "saved", "weight": 1},
    },
    "objective": {"action": "save", "window_seconds": 100},
    "context_matches": {"daypart": {"document_field": "editions", "boost": 0.1}},
}


@pytest.fixture
def db():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE events(app TEXT,actor TEXT,surface TEXT,policy_revision INTEGER,event_id TEXT,
      document_id TEXT,occurred REAL,received REAL,body TEXT,decision_context TEXT,doc_length INTEGER,effective INTEGER,
      PRIMARY KEY(app,event_id));
    CREATE TABLE policies(app TEXT,surface TEXT,revision INTEGER,body TEXT);
    CREATE TABLE coverage(app TEXT,surface TEXT,start REAL,end REAL);
    """)
    learning.init_learning(db)
    db.execute("INSERT INTO policies VALUES (?,?,?,?)", (*SCOPE, json.dumps(POLICY)))
    yield db
    db.close()


def record(
    db,
    t,
    eid,
    action,
    visit="v",
    *,
    actor="user:reader",
    doc="article",
    received=None,
    **kwargs,
):
    body = dict(event_id=eid, action=action, document_id=doc, **kwargs)
    if visit:
        body["visit_id"] = visit
    db.execute(
        "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,1)",
        (
            SCOPE[0],
            actor,
            SCOPE[1],
            1,
            eid,
            doc,
            t,
            received if received is not None else t,
            json.dumps(body),
            '{"daypart":"morning"}',
            750,
        ),
    )


def test_asof_snapshot_label_and_coverage(db):
    record(db, 100, "open", "open", impression_token="card")
    record(db, 105, "progress1", "progress", value=0.4)
    record(db, 107, "late", "detail", value=1, received=112)
    record(db, 111, "after", "progress", value=1)
    assert learning.score_visit(db, *SCOPE, "user:reader", "article", "v", 109) is None
    at_cutoff = learning.score_visit(db, *SCOPE, "user:reader", "article", "v", 110)
    for when in (112, 180, 500):
        now = learning.score_visit(db, *SCOPE, "user:reader", "article", "v", when)
        assert now["features"] == at_cutoff["features"]
    assert at_cutoff["features"]["obs:progress:value"] == 0.4
    assert at_cutoff["features"]["obs:detail:seen"] == 0
    assert at_cutoff["fixed_contribution"] == pytest.approx(0.14)
    record(
        db,
        130,
        "retained",
        "save",
        None,
        impression_token="card",
        state_revision=1,
        value=True,
    )
    db.execute("INSERT INTO coverage VALUES ('reader','home',100,160)")
    assert learning.visits(db, *SCOPE, 250) == []
    db.execute("INSERT INTO coverage VALUES ('reader','home',160,500)")
    assert learning.visits(db, *SCOPE, 200) == []
    assert [v["label"] for v in learning.visits(db, *SCOPE, 250)] == [1]
    record(db, 170, "undo", "save", None, value=False, state_revision=2)
    assert [v["label"] for v in learning.visits(db, *SCOPE, 250)] == [0]


def test_one_confirmed_occurrence_one_visit(db):
    p = {
        **POLICY,
        "actions": {**POLICY["actions"], "import": {"kind": "outcome", "weight": 1}},
        "objective": {"action": "import", "window_seconds": 100},
    }
    db.execute("UPDATE policies SET body=?", (json.dumps(p),))
    db.execute("INSERT INTO coverage VALUES ('reader','home',0,500)")
    record(db, 10, "o1", "open", "v1", impression_token="c")
    record(db, 25, "o2", "open", "v2", impression_token="d")
    record(
        db,
        50,
        "i",
        "import",
        None,
        impression_token="c",
        occurrence_id="a1",
        occurrence_revision=1,
        status="confirmed",
    )
    assert [v["label"] for v in learning.visits(db, *SCOPE, 200)] == [1, 0]
    record(
        db,
        55,
        "undo",
        "import",
        None,
        occurrence_id="a1",
        occurrence_revision=2,
        status="retracted",
    )
    assert [v["label"] for v in learning.visits(db, *SCOPE, 200)] == [0, 0]


def populate(db, world, total=1000):
    rng = np.random.default_rng(842)
    db.execute("INSERT INTO coverage VALUES ('reader','home',0,1000000)")
    for i in range(total):
        actor = "user:" + str(i % 50)
        doc = str(i)
        visit = "v" + str(i)
        # The fixed rule gives identical weight to two different kinds of evidence.
        progress, detail = rng.random(2)
        kwargs = {"actor": actor, "doc": doc}
        t = i * 200
        record(db, t, doc + "o", "open", visit, **kwargs)
        record(db, t + 1, doc + "p", "progress", visit, value=progress, **kwargs)
        record(db, t + 2, doc + "d", "detail", visit, value=detail, **kwargs)
        probability = (
            1 / (1 + np.exp(-10 * (progress - detail))) if world == "signal" else 0.5
        )
        if rng.random() < probability:
            record(
                db,
                t + 30,
                doc + "s",
                "save",
                visit,
                value=True,
                state_revision=1,
                **kwargs,
            )


@pytest.mark.parametrize(
    "world,expected", [("signal", "eligible"), ("noise", "rejected")]
)
def test_validation_and_activation(db, world, expected):
    populate(db, world)
    report = learning.train(db, *SCOPE, 300000)
    assert report["status"] == expected
    assert report["counts"]["total"] == 1000
    assert report["metrics"]["test_actors"] == 50
    assert (
        sum(b["n"] for b in report["metrics"]["calibration"])
        == report["counts"]["test"]
    )
    assert learning.versions(db, *SCOPE)["active"] == 0
    if expected == "eligible":
        assert min(report["metrics"]["relative_gain"].values()) >= 0.02
        assert learning.promote(db, *SCOPE, report["version"]) == 1
        prediction = learning.score_visit(db, *SCOPE, "user:0", "0", "v0", 110)
        assert prediction["version"] == 1 and 0 < prediction["probability"] < 1
        logit = prediction["intercept"] + sum(prediction["log_odds_terms"].values())
        assert prediction["probability"] == pytest.approx(1 / (1 + math.exp(-logit)))
        # Fixed estimates tie on these visits. The learned scorer recovers the
        # known direction of each signal while holding context and length fixed.
        for tag, progress, detail in (("high", 0.9, 0.1), ("low", 0.1, 0.9)):
            record(db, 310000, tag + "o", "open", doc=tag)
            record(db, 310002, tag + "p", "progress", doc=tag, value=progress)
            record(db, 310003, tag + "d", "detail", doc=tag, value=detail)
        high, low = [
            learning.score_visit(db, *SCOPE, "user:reader", tag, "v", 310010)
            for tag in ("high", "low")
        ]
        assert high["fixed_contribution"] == pytest.approx(low["fixed_contribution"])
        assert high["probability"] > low["probability"]
        assert high["contribution"] > low["contribution"]
        assert learning.rollback(db, *SCOPE) == 0
    else:
        with pytest.raises(ValueError):
            learning.promote(db, *SCOPE, report["version"])
    assert learning.train(db, *SCOPE, 300001)["status"] == "no_new_data"


def test_sparse_data_cannot_promote(db):
    populate(db, "signal", total=9)
    report = learning.train(db, *SCOPE, 300000)
    assert report["status"] == "insufficient" and report["version"] is None
    assert learning.versions(db, *SCOPE) == {"active": 0, "versions": []}


def test_new_policy_organic_undo_applies_to_retained_target(db):
    db.execute("INSERT INTO coverage VALUES ('reader','home',0,500)")
    other = {
        "revision": 2,
        "actions": {"saved_toggle": {"kind": "state", "weight": 1, "key": "saved"}},
    }
    db.execute(
        "INSERT INTO policies VALUES (?,?,?,?)",
        ("reader", "library", 2, json.dumps(other)),
    )
    record(db, 10, "o", "open")
    record(db, 40, "save", "save", value=True, state_revision=1)
    record(
        db,
        60,
        "undo",
        "saved_toggle",
        None,
        value=False,
        state_revision=2,
        received=200,
    )
    db.execute(
        "UPDATE events SET surface='library',policy_revision=2 WHERE event_id='undo'"
    )
    assert [v["label"] for v in learning.visits(db, *SCOPE, 150)] == [1]
    assert [v["label"] for v in learning.visits(db, *SCOPE, 250)] == [0]


def test_later_visit_reusing_token_cannot_rewrite_snapshot(db):
    record(db, 10, "open", "open", None, impression_token="one-card")
    record(db, 13, "pct", "progress", None, impression_token="one-card", value=0.4)
    orig = learning.score_visit(db, *SCOPE, "user:reader", "article", "one-card", 20)
    record(db, 91, "again", "open", "new-visit", impression_token="one-card")
    assert (
        learning.score_visit(db, *SCOPE, "user:reader", "article", "one-card", 120)
        == orig
    )
