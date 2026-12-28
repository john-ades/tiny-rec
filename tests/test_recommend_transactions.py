"""Deterministically change one input between the WAL snapshot and the commit."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from functools import partial

import pytest
from fastapi.testclient import TestClient
from test_phase3_vectorized_retrieval import _populate
from test_phase5_concurrency import NOW, POLICY, SCOPE, _request

from tiny_rec import api, bandit, engine, feed, learning, ranking, rollout, store


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "recommend.sqlite"
    store.initialize(path)
    core = engine.Engine()
    with closing(store.connect(path)) as db:
        engine.write_policy(db, *SCOPE[:2], POLICY)
        _populate(db, core, 24, 8)
        yield core, db, partial(store.connect, path)


def test_readonly_cold_inventory_and_transaction_free_draw(catalog, monkeypatch):
    core, writer, connect = catalog
    with closing(connect()) as reader:
        reader.execute("PRAGMA query_only=ON")
        snapshot = core.catalog(reader, "app")
        cache = {}
        key, labels, payload = feed.inventory(
            reader,
            "app",
            snapshot.public_docs,
            snapshot.generation,
            feed.Settings(),
            cache,
            snapshot.public_digest,
            readonly=True,
        )
        assert len(store.loads(payload)) == len(labels) == 24
        assert not cache and not reader.total_changes

    db = connect()
    trace = []
    db.set_trace_callback(trace.append)
    calls = []

    def outside_transaction(fn):
        def checked(*args, **kwargs):
            assert not db.in_transaction
            assert not db.total_changes
            calls.append(fn.__name__)
            return fn(*args, **kwargs)

        return checked

    monkeypatch.setattr(feed, "clusters", outside_transaction(feed.clusters))
    monkeypatch.setattr(ranking, "rank", outside_transaction(ranking.rank))
    result = core.recommend_concurrent(lambda: db, "app", _request("u", "one"), NOW)
    assert calls == ["clusters", "rank"]
    read, write = trace[: trace.index("COMMIT")], trace[trace.index("COMMIT") + 1 :]
    assert read[0] == "BEGIN" and all(sql.startswith("SELECT") for sql in read[1:])
    assert write[0] == "BEGIN IMMEDIATE" and write[-1] == "COMMIT"
    assert writer.execute("SELECT id FROM feed_inventories").fetchone()[0] == key
    assert writer.execute("SELECT COUNT(*) FROM impressions").fetchone()[0] == len(
        result["items"]
    )


def test_read_only_exits_and_busy_commit_over_http(catalog, monkeypatch):
    _, writer, connect = catalog
    auth = {"token": {"app": "app", "scopes": ["recommend"]}}
    app = api.create_app(connect.args[0], auth, lambda: NOW)
    trace = []

    def impatient(path):
        db = store.connect(path)
        db.execute("PRAGMA busy_timeout=1")
        db.set_trace_callback(trace.append)
        return db

    monkeypatch.setattr(api, "connect", impatient)
    request = _request("u", "one")
    with TestClient(app, headers={"Authorization": "Bearer token"}) as client:

        def draw(**kwargs):
            return client.post("/v1/recommend", json=dict(request, **kwargs))

        first = draw()
        assert first.status_code == 200
        trace.clear()
        writer.execute("BEGIN IMMEDIATE")
        assert draw().json() == first.json()
        assert draw(limit=2).json()["code"] == "idempotency_conflict"
        assert (
            draw(request_id="two", min_profile_revision=2).json()["code"]
            == "profile_watermark_unavailable"
        )
        assert "BEGIN IMMEDIATE" not in trace
        busy = draw(request_id="two")
        assert busy.status_code == 503 and busy.json()["code"] == "unavailable"
        assert trace.count("BEGIN IMMEDIATE") == 1
        writer.rollback()
        assert draw(request_id="two").status_code == 200


@pytest.mark.parametrize(
    "change",
    [
        "catalog",
        "policy",
        "profile",
        "visibility",
        "popularity",
        "logistic",
        "vw",
        "frozen",
        "trial",
        "prune",
    ],
)
def test_stale_draw_recomputed_once_under_writer(catalog, monkeypatch, change):
    core, writer, connect = catalog
    actor = next(str(i) for i in range(100) if not rollout.arm(SCOPE, 1, f"user:{i}"))
    request = _request(actor, "race")
    if change == "popularity":
        with writer:
            experiment = {"control": "popular", "control_fraction": 1, "id": "pop"}
            engine.write_policy(
                writer, *SCOPE[:2], dict(POLICY, revision=2, experiment=experiment)
            )
    if change in ("visibility", "popularity"):
        viewer = actor if change == "visibility" else "another"
        prior = core.recommend_concurrent(connect, "app", _request(viewer, "pre"), NOW)
    if change == "prune":
        snapshot = core.catalog(writer, "app")
        with writer:
            core._inventory(
                writer,
                "app",
                snapshot,
                snapshot.public_docs,
                feed.Settings(),
                True,
                set(),
            )

    def mutate(doc):
        if change == "catalog":
            core.document(writer, "app", doc, 2, None)
        elif change == "policy":
            engine.write_policy(writer, *SCOPE[:2], dict(POLICY, revision=2))
        elif change == "profile":
            writer.execute(
                "INSERT INTO profiles VALUES ('app',?,1)", ("user:" + actor,)
            )
        elif change in ("visibility", "popularity"):
            card = prior["items"][0]
            batch = {
                "actor": {"kind": "user", "id": viewer},
                "surface": "home",
                "policy_revision": prior["policy_revision"],
                "events": [
                    {
                        "event_id": "view",
                        "action": "$visible",
                        "document_id": card["document_id"],
                        "occurred_at": datetime.fromtimestamp(NOW, UTC).isoformat(),
                        "impression_token": card["impression_token"],
                    }
                ],
            }
            assert (
                engine.ingest(writer, "app", batch, {"events"}, NOW)["results"][0][
                    "status"
                ]
                == "accepted"
            )
            assert engine.profile_revision(writer, "app", "user:" + actor) == 0
        elif change == "logistic":
            learning._activate(writer, SCOPE, 1)
        elif change == "vw":
            # An unavailable new model should trigger recovery on the retry.
            bandit._activate(writer, SCOPE, 1)
        elif change == "frozen":
            rollout.freeze(writer, SCOPE)
        elif change == "trial":
            writer.execute(
                """INSERT INTO adaptive_trials VALUES (?,?,?,1,0,0,?,?,60,'running','{}')""",
                (*SCOPE, NOW - 1, NOW + 100),
            )
        elif change == "prune":
            assert writer.execute("DELETE FROM feed_inventories").rowcount == 1

    compute = core._compute_recommend
    db = connect()
    attempts = []

    def race(state):
        assert db.in_transaction == bool(attempts)
        decision = compute(state)
        attempts.append(decision.response)
        if len(attempts) == 1:
            with writer:
                mutate(decision.response["items"][0]["document_id"])
        return decision

    monkeypatch.setattr(core, "_compute_recommend", race)
    response = core.recommend_concurrent(lambda: db, "app", request, NOW)
    assert len(attempts) == 2 and response == attempts[1]
    tokens = {
        r[0]
        for r in writer.execute("SELECT token FROM impressions WHERE request_id='race'")
    }
    assert tokens == {item["impression_token"] for item in response["items"]}
    assert tokens.isdisjoint(item["impression_token"] for item in attempts[0]["items"])
    raw = writer.execute(
        "SELECT audit FROM decisions WHERE request_id='race'"
    ).fetchone()[0]
    audit = store.loads(raw)
    info = audit["feed"]
    assert (
        len(feed.load_inventory(writer, "app", info["inventory"]))
        == info["eligible_count"]
    )
    if change == "visibility":
        assert info["seen_count"] == 1
    elif change == "trial":
        assert info["trial"] == {"version": 1, "arm": "control"}
    elif change == "vw":
        assert info["model_fallback"] == "scoring_error"
        assert rollout.state(writer, SCOPE)["frozen"]
    elif change == "logistic":
        assert audit["logistic_version"] == 1
    elif change == "catalog":
        assert info["eligible_count"] == 23
    elif change == "policy":
        assert response["policy_revision"] == 2
    elif change == "profile":
        assert response["profile_revision"] == 1


def test_failed_ledger_write_rolls_back_enrollment_and_inventories(catalog):
    core, db, connect = catalog
    actor = next(str(i) for i in range(100) if not rollout.arm(SCOPE, 1, f"user:{i}"))
    request = _request(actor, "retry")
    with db:
        db.execute(
            "INSERT INTO adaptive_trials VALUES (?,?,?,1,0,0,?,?,60,'running','{}')",
            (*SCOPE, NOW - 1, NOW + 100),
        )
        db.execute(
            "INSERT INTO states VALUES ('app',?,'d000023','hide',1,1,0,1)",
            ("user:" + actor,),
        )
        db.execute("""CREATE TRIGGER fail BEFORE INSERT ON decisions
                      BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
        core.recommend_concurrent(connect, "app", request, NOW)
    for table in ("adaptive_actors", "feed_inventories", "impressions", "decisions"):
        assert not db.execute(f"SELECT 1 FROM {table}").fetchone()
    assert not core.groups and not core.base_groups
    db.execute("DROP TRIGGER fail")
    assert core.recommend_concurrent(connect, "app", request, NOW)["items"]
    assert db.execute("SELECT COUNT(*) FROM feed_inventories").fetchone()[0] == 2
    assert db.execute("SELECT COUNT(*) FROM adaptive_actors").fetchone()[0] == 1


def test_late_inventory_publish_cannot_pin_replaced_base(catalog):
    core, db, _ = catalog
    snapshot = core.catalog(db, "app")
    hidden = {"d000002"}
    docs = snapshot.select(snapshot.public, hidden)

    def pending():
        plan = core._inventory_plan(
            db, "app", snapshot, docs, feed.Settings(), True, hidden
        )
        plan.resolve()
        return plan

    # Two cold workers finish in reverse order. Only the first publisher's
    # copy of the public base should survive in either cache.
    late = pending()
    winner = pending()
    for plan in (winner, late):
        with db:
            plan.persist(db)
        plan.publish()
    assert core.base_groups[winner.base.key] is winner.base_groups
    assert core.groups[winner.delta.key]._base is winner.base_groups

    # Another request borrows that base and stages a new subset. If the base
    # leaves the LRU during scoring, the subset can still be stored on disk.
    hidden = {"d000003"}
    docs = snapshot.select(snapshot.public, hidden)
    delayed = pending()
    core.base_groups.clear()
    core.groups.clear()
    with db:
        delayed.persist(db)
    delayed.publish()
    assert not core.groups and not core.base_groups
    assert len(feed.load_inventory(db, "app", delayed.delta.key)) == 23
