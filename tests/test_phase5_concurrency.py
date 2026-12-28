"""Real WAL races, consistent trial assignments, and parallel warm retrieval."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from functools import partial
from itertools import count
from statistics import median
from threading import Barrier, Event
from time import perf_counter

from fastapi.testclient import TestClient
from test_phase3_vectorized_retrieval import _populate

from tiny_rec import adaptive, api, engine, ranking, rollout, signals, store, trial

SCOPE = ("app", "home", 1)
NOW = 1_700_000_000
POLICY = {
    "revision": 1,
    "actions": {
        "save": {"kind": "state", "key": "saved", "weight": 1},
        "dislike": {
            "kind": "state",
            "key": "disliked",
            "weight": -1,
            "control": "hide",
        },
    },
    "objective": {"action": "save", "window_seconds": 60},
}


def _request(actor, key):
    return {
        "request_id": key,
        "actor": {"kind": "user", "id": actor},
        "surface": "home",
        "limit": 5,
        "eligibility": {"mode": "public"},
        "seed_document_ids": ["d000000"],
    }


def _start_trial(db):
    engine.write_policy(db, *SCOPE[:2], POLICY)
    _populate(db, engine.Engine(), 300, 16)
    spec = {
        "schema": signals.SCHEMA,
        "personal": False,
        "spaces": {"dense": 1},
        "weight": 1.0,
        "base_rate": 0.5,
    }
    with signals.fit([], spec["spaces"]) as ws:
        adaptive._start(db, SCOPE, NOW - 10, 0, 0, {}, (ranking._save(ws), spec, set()))


def _write_feedback(client, actor, card):
    def event(key, action, **kwargs):
        return {
            "event_id": key,
            "document_id": card["document_id"],
            "action": action,
            "occurred_at": datetime.fromtimestamp(NOW, UTC).isoformat(),
            **kwargs,
        }

    for batch in (
        [
            event("view", "$visible", impression_token=card["impression_token"]),
            event("save", "save", value=True, state_revision=1),
        ],
        [event("hide", "dislike", value=True, state_revision=1)],
        [event("undo", "dislike", value=False, state_revision=2)],
    ):
        response = client.post(
            "/v1/events",
            json={
                "actor": {"kind": "user", "id": actor},
                "surface": "home",
                "policy_revision": 1,
                "events": batch,
            },
        )
        assert response.status_code == 200, response.text
        assert all(r["status"] == "accepted" for r in response.json()["results"])
        if batch[0]["event_id"] == "hide":
            draw = client.post("/v1/recommend", json=_request(actor, "hidden"))
            assert draw.status_code == 200, draw.text
            assert card["document_id"] not in {
                d["document_id"] for d in draw.json()["items"]
            }


def test_eight_http_workers_share_one_wal_and_trial(tmp_path, monkeypatch):
    path = tmp_path / "trial.sqlite"
    credentials = {
        "token": {"app": "app", "scopes": ["recommend", "events", "catalog"]}
    }
    app = api.create_app(path, credentials, lambda: NOW)
    with closing(store.connect(path)) as db, db:
        _start_trial(db)

    # Every racer must reach ranking before any of them can commit. A write
    # transaction or scoring lock held across ranking would deadlock here.
    ready = Event()
    race = Barrier(8, action=ready.set, timeout=10)
    rank = ranking.rank

    def overlap(*args, **kwargs):
        if not ready.is_set():
            race.wait()
        return rank(*args, **kwargs)

    monkeypatch.setattr(ranking, "rank", overlap)
    challenger = next(str(i) for i in range(200) if rollout.arm(SCOPE, 1, f"user:{i}"))
    control = next(str(i) for i in range(200) if not rollout.arm(SCOPE, 1, f"user:{i}"))
    retry = _request(challenger, "retry")
    conflict = _request(control, "conflict")
    bodies = (
        [retry] * 4
        + [conflict, dict(conflict, limit=2)]
        + [_request(challenger, "same-actor-1"), _request(challenger, "same-actor-2")]
    )
    with (
        TestClient(app, headers={"Authorization": "Bearer token"}) as client,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):

        def draw(body):
            return client.post("/v1/recommend", json=body)

        responses = list(pool.map(draw, bodies))
        assert ready.is_set()
        assert [r.status_code for r in responses[:4]] == [200] * 4
        first = responses[0].json()
        assert all(r.json() == first for r in responses[1:4])
        assert sorted(r.status_code for r in responses[4:6]) == [200, 409]
        loser = next(r for r in responses[4:6] if r.status_code == 409)
        assert loser.json()["code"] == "idempotency_conflict"
        assert [r.status_code for r in responses[6:]] == [200, 200]
        assert draw(retry).json() == first

        # Exercise HTTP catalog writes, visibility, reversible state, new
        # enrollments and concurrent requests for the actor receiving feedback.
        start = Barrier(8, timeout=10)

        def mixed(lane):
            start.wait()
            if lane == 0:
                _write_feedback(client, challenger, first["items"][0])
            elif lane == 1:
                for rev in range(2, 8):
                    result = client.put(
                        "/v1/documents/d000099",
                        json={
                            "revision": rev,
                            "visibility": "public",
                            "parts": [
                                {
                                    "name": "topic",
                                    "space_id": "dense",
                                    "vector": [rev] + [1] * 15,
                                }
                            ],
                        },
                    )
                    assert result.status_code == 200, result.text
            else:
                for i in range(6):
                    key = f"wave-{lane}-{i}"
                    result = draw(_request(challenger if lane == 2 else key, key))
                    assert result.status_code == 200, result.text

        list(pool.map(mixed, range(8)))

    with closing(store.connect(path)) as db, db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        rows = db.execute(
            "SELECT response FROM decisions WHERE request_id='retry'"
        ).fetchall()
        assert len(rows) == 1 and store.loads(rows[0][0]) == first
        tokens = db.execute(
            "SELECT token FROM impressions WHERE request_id='retry'"
        ).fetchall()
        assert len(tokens) == len(first["items"])
        assert {row[0] for row in tokens} == {
            item["impression_token"] for item in first["items"]
        }
        assert (
            db.execute(
                "SELECT COUNT(*) FROM decisions WHERE request_id='conflict'"
            ).fetchone()[0]
            == 1
        )
        assert (
            db.execute("SELECT COUNT(*) FROM events WHERE effective=1").fetchone()[0]
            == 4
        )
        assert (
            db.execute("SELECT value FROM states WHERE key='disliked'").fetchone()[0]
            == 0
        )
        assert (
            db.execute("SELECT revision FROM documents WHERE id='d000099'").fetchone()[
                0
            ]
            == 7
        )
        running = rollout.running(db, SCOPE)
        assert running and running["ends"] - running["started"] == rollout.DURATION
        enrolled = {row[0] for row in db.execute("SELECT actor FROM adaptive_actors")}
        assert len(enrolled) == 32
        draws = db.execute("SELECT actor, audit FROM decisions").fetchall()
        # One winner per contested ID, two other draws in the first wave,
        # six workers making six draws each, and one read after hiding.
        assert len(draws) == 2 + 2 + 6 * 6 + 1
        assert enrolled == {actor for actor, _ in draws}
        first_feeds = [
            actor for actor, audit in draws if store.loads(audit)["feed"]["first_feed"]
        ]
        assert sorted(first_feeds) == sorted(enrolled)
        end = running["ends"] + running["horizon"]
        db.execute(
            "INSERT INTO experiment_coverage VALUES (?,?,?,?,?)",
            (*SCOPE, running["started"], end),
        )
        _, report = trial.assess(db, SCOPE, running, POLICY, end)
        assert report["coverage_missing"] == 0
        assert report["control_n"] > 0 and report["treatment_n"] > 0
        assert not report.get("inconsistent") and "guards" in report


def test_four_workers_improve_warm_throughput(tmp_path, check_timing):
    path = tmp_path / "warm.sqlite"
    store.initialize(path)
    core = engine.Engine()
    connect = partial(store.connect, path)
    with closing(connect()) as db:
        engine.write_policy(db, *SCOPE[:2], {"revision": 1, "actions": {}})
        _populate(db, core, 50_000, 384)

        def draw(i):
            request = _request(str(i % 16), str(i))
            request["seed_document_ids"] = [f"d{j:06}" for j in range(16)]
            result = core.recommend_concurrent(connect, "app", request, NOW)
            assert len(result["items"]) == request["limit"]

        # Warm the cached catalog, inventory, and every actor's first feed.
        ids = count()
        for _ in range(16):
            draw(next(ids))
        times = {1: [], 4: []}
        for workers in (1, 4, 4, 1, 1, 4):
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(draw, [next(ids) for _ in range(workers)]))
                requests = [next(ids) for _ in range(24)]
                start = perf_counter()
                list(pool.map(draw, requests))
                times[workers].append(perf_counter() - start)
        assert db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == next(ids)
        check_timing("Four workers vs one", median(times[4]), median(times[1]), "s")
