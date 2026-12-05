from datetime import UTC, datetime

import numpy as np

from tiny_rec import bandit, engine, store


class VectorFixture:
    space_id = "test-only"

    def encode(self, texts):
        return np.eye(2, 384, dtype=float)[[0 if s == "initial" else 1 for s in texts]]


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
                "parts": [{"name": "title", "text": text}],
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
        svc = engine.Engine(VectorFixture())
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
        assert rows[0]["rewards"] == [0, None] and rows[0]["matured_at"] == 109
        assert bandit._rewards(db, ("app", "home", 1), 107)[0][0]["rewards"] == [
            1,
            None,
        ]


def test_offline_rebuild_persists_vw_rollback_and_retry(tmp_path):
    p = tmp_path / "versions.sqlite3"
    store.initialize(p)
    db = store.connect(p)
    svc = engine.Engine(VectorFixture())
    with db:
        install(db, svc, {"kind": "outcome", "weight": 1})
        db.execute("INSERT INTO coverage VALUES ('app','home',0,99999)")
        for i in range(1000):
            t = i * 10
            actor = f"u{i}"
            item = select(db, svc, actor, str(i), t, 1)[0]
            send(db, actor, f"v{i}", item, t + 1, "$visible")
            if item["document_id"] == "b":
                send(
                    db,
                    actor,
                    f"o{i}",
                    item,
                    t + 2,
                    "goal",
                    occurrence_id=f"occ{i}",
                    occurrence_revision=1,
                    status="confirmed",
                )
    batch = bandit.update(db, "app", "home", 1, 10001)
    assert batch["status"] == "promoted", batch
    assert batch["active"] == 1 and batch["version"] == 1
    db.close()
    db = store.connect(p)
    try:
        assert bandit.versions(db, "app", "home", 1)["active"] == 1
        assert len(bandit.versions(db, "app", "home", 1)["versions"]) == 1
        assert bandit.update(db, "app", "home", 1, 10005)["status"] == "no_new_data"
        with db:
            top = select(db, svc, "fresh", "check", 10010, 2)
            assert len(top) == 2
            assert (
                db.execute(
                    "SELECT vw_version FROM decisions WHERE request_id='check'"
                ).fetchone()[0]
                == 1
            )
        assert bandit.rollback(db, "app", "home", 1) == 0
        assert bandit.status(db, "app", "home", 1)["active"] == 0
    finally:
        db.close()
