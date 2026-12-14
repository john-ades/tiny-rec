from datetime import UTC, datetime

import pytest

from tiny_rec import bandit, engine, store


def install(db, service, mapping):
    policy = {
        "revision": 1,
        "objective": {"action": "goal", "window_seconds": 5},
        "actions": {"goal": mapping},
    }
    engine.write_policy(db, "app", "home", policy)
    for key, text in [("a", "initial"), ("b", "alternative")]:
        service.document(
            db,
            "app",
            key,
            1,
            {
                "revision": 1,
                "visibility": "public",
                "metadata": {"topic": text},
                "parts": [
                    {
                        "name": "title",
                        "space_id": "topics",
                        "vector": [1, 0] if key == "a" else [0, 1],
                    }
                ],
            },
        )


def select(db, svc, actor, request, t, limit):
    return svc.recommend(
        db,
        "app",
        {
            "actor": {"kind": "user", "id": actor},
            "surface": "home",
            "request_id": request,
            "eligibility": {"mode": "public"},
            "seed_document_ids": ["a"],
            "limit": limit,
        },
        t,
    )["items"]


def send(db, actor, eid, item, t, action, *, received=None, organic=False, **extra):
    event = {
        "event_id": eid,
        "document_id": item["document_id"],
        "action": action,
        "occurred_at": datetime.fromtimestamp(t, UTC).isoformat(),
        **extra,
    }
    if not organic:
        event["impression_token"] = item["impression_token"]
    result = engine.ingest(
        db,
        "app",
        {
            "actor": {"kind": "user", "id": actor},
            "surface": "home",
            "policy_revision": 1,
            "events": [event],
        },
        {"events", "outcomes"},
        t if received is None else received,
    )
    assert result["results"][0]["status"] == "accepted"


def test_attribution_requires_visible_and_mature_and_tracks_organic_undo(tmp_path):
    p = tmp_path / "state.sqlite3"
    store.initialize(p)
    with store.connect(p) as db:
        svc = engine.Engine()
        install(db, svc, {"kind": "state", "key": "saved", "weight": 1})
        first, unseen = select(db, svc, "u", "r", 100, 2)
        send(db, "u", "vis", first, 101, "$visible")
        send(db, "u", "save", first, 102, "goal", value=True, state_revision=1)
        send(db, "u", "unseen-save", unseen, 102, "goal", value=True, state_revision=1)
        assert bandit._rewards(db, ("app", "home", 1), 104)[0] == []
        assert bandit._rewards(db, ("app", "home", 1), 107)[0] == []
        db.execute("INSERT INTO coverage VALUES ('app','home',99,110)")
        rows, counts = bandit._rewards(db, ("app", "home", 1), 107)
        assert rows[0]["rewards"] == [1, None] and counts["unseen"] == 1
        send(
            db,
            "u",
            "undo",
            first,
            104,
            "goal",
            value=False,
            state_revision=2,
            received=109,
            organic=True,
        )
        rows, _ = bandit._rewards(db, ("app", "home", 1), 110)
        assert rows[0]["rewards"] == [0, None]
        assert bandit._rewards(db, ("app", "home", 1), 107)[0][0]["rewards"] == [
            1,
            None,
        ]


def test_train_is_separate_from_activation(tmp_path):
    path = tmp_path / "versions.sqlite3"
    store.initialize(path)
    db = store.connect(path)
    svc = engine.Engine()
    scope = ("app", "home", 1)
    with db:
        install(db, svc, {"kind": "outcome", "weight": 1})
        db.execute("INSERT INTO coverage VALUES ('app','home',0,500)")
        assert bandit.train(db, *scope, 200)["version"] is None
        for i in range(20):
            actor = f"u{i}"
            item = select(db, svc, actor, str(i), 100, 1)[0]
            send(db, actor, f"v{i}", item, 101, "$visible")
            if i % 2:
                send(
                    db,
                    actor,
                    f"goal{i}",
                    item,
                    102,
                    "goal",
                    occurrence_id=str(i),
                    occurrence_revision=1,
                    status="confirmed",
                )
        assert bandit.train(db, *scope, 200)["version"] == 1
        assert bandit.versions(db, *scope)["active"] == 0
        assert bandit.train(db, *scope, 201)["version"] == 2
        assert bandit.promote(db, *scope, 1) == 1
        with pytest.raises(ValueError):
            bandit.promote(db, *scope, 2)
    db.close()
    db = store.connect(path)
    try:
        with db:
            assert bandit.versions(db, *scope)["active"] == 1
            assert len(select(db, svc, "fresh", "check", 210, 2)) == 2
            assert (
                db.execute(
                    "SELECT vw_version FROM decisions WHERE request_id='check'"
                ).fetchone()[0]
                == 1
            )
            assert bandit.rollback(db, *scope) == 0
            assert bandit.versions(db, *scope)["active"] == 0
    finally:
        db.close()


@pytest.mark.parametrize(
    ("mapping", "data"),
    [
        (
            {"kind": "state", "key": "saved", "weight": 1},
            {"value": True, "state_revision": 1},
        ),
        ({"kind": "observation", "reducer": "presence", "weight": 1}, {}),
        (
            {"kind": "outcome", "weight": 1},
            {"occurrence_id": "buy", "occurrence_revision": 1, "status": "confirmed"},
        ),
    ],
)
def test_same_time_linked_action_counts_once(tmp_path, mapping, data):
    path = tmp_path / "state.sqlite"
    store.initialize(path)
    with store.connect(path) as db:
        svc = engine.Engine()
        install(db, svc, mapping)
        db.execute("INSERT INTO coverage VALUES ('app','home',0,500)")
        card = select(db, svc, "u", "r", 100, 1)[0]
        send(db, "u", "v", card, 101, "$visible")
        send(db, "u", "a", card, 101, "goal", **data)
        rows, _ = bandit._rewards(db, ("app", "home", 1), 120)
        assert [r["rewards"] for r in rows] == [[1]]
