"""Profile erasure across the HTTP, embedded, CLI and read-only evaluation APIs."""

import json
from contextlib import closing

import pytest
import test_api
from fastapi.testclient import TestClient
from test_adaptive import command
from test_signals import SCOPE, audit, populate, request

from evals.__main__ import main as evaluate
from tiny_rec import (
    adaptive,
    api,
    bandit,
    cli,
    engine,
    maintenance,
    rollout,
    signals,
    store,
)

serving_api = test_api.api
URL = "/v1/profiles"
TARGET = {"kind": "user", "id": "target"}
TABLES = (
    "impressions",
    "decisions",
    "events",
    "states",
    "evidence",
    "occurrences",
    "profiles",
    "adaptive_actors",
    "personal_readers",
)
ERASE = {"Authorization": "Bearer erase"}


@pytest.fixture
def admin(serving_api):
    _, path, *_ = serving_api
    auth = {"erase": {"app": "one", "scopes": ["profiles"]}}
    with TestClient(api.create_app(path, auth)) as client:
        yield client


def _rows(db, app, key):
    return {
        table: db.execute(
            f"SELECT * FROM {table} WHERE app=? AND actor=? ORDER BY rowid", (app, key)
        ).fetchall()
        for table in TABLES
    }


def _activity(serving_api, token, actor, prefix):
    client, _, _, _, body, env, event = serving_api
    headers = {"Authorization": f"Bearer {token}"}
    rec = (
        client.post(
            "/v1/recommend",
            headers=headers,
            json=dict(body, actor=actor, request_id=prefix),
        )
        .raise_for_status()
        .json()
    )
    impression = next(
        item["impression_token"]
        for item in rec["items"]
        if item["document_id"] == "apple"
    )
    events = [
        event(prefix + "v", "$visible", impression_token=impression),
        event(prefix + "o", "open"),
        event(prefix + "h", "hide", value=True, state_revision=1),
        event(
            prefix + "i",
            "import",
            occurrence_id=prefix,
            status="confirmed",
            occurrence_revision=1,
        ),
    ]
    result = (
        client.post(
            "/v1/events", headers=headers, json=dict(env, actor=actor, events=events)
        )
        .raise_for_status()
        .json()
    )
    assert [r["status"] for r in result["results"]] == ["accepted"] * 4


@pytest.fixture
def populated(serving_api):
    _, path, now, *_ = serving_api
    for token, app, actors in [
        (
            "A",
            "one",
            [TARGET, dict(TARGET, kind="guest"), dict(TARGET, id="bystander")],
        ),
        ("B", "two", [TARGET]),
    ]:
        for index, actor in enumerate(actors):
            _activity(serving_api, token, actor, str(index))
        with closing(store.connect(path)) as db, db:
            db.execute(
                """INSERT INTO adaptive_trials
                   (app,surface,policy_revision,version,started,ends,status)
                   VALUES (?,'home',1,1,?,?,'running')""",
                (app, now[0], now[0] + rollout.DURATION),
            )
            db.execute(
                "INSERT INTO vw_versions VALUES (?,'home',1,1,?,'{}',?)",
                (app, b"model", now[0]),
            )
            for actor in actors:
                key = engine.actor_key(actor)
                db.execute(
                    "INSERT INTO adaptive_actors VALUES (?,'home',1,1,?,?,0)",
                    (app, key, now[0]),
                )
                db.execute(
                    "INSERT INTO personal_readers VALUES (?,'home',1,1,?)", (app, key)
                )
    return path


def test_delete_is_scoped_and_idempotent(populated, admin):
    with closing(store.connect(populated)) as db:
        assert all(_rows(db, "one", "user:target").values())
        others = [
            ("one", "guest:target"),
            ("one", "user:bystander"),
            ("two", "user:target"),
        ]
        before = [_rows(db, *pair) for pair in others]
        for expected in (True, False):
            result = admin.delete(URL, params=TARGET, headers=ERASE)
            assert result.status_code == 200
            api.validator("ProfileDeleteResponse").validate(result.json())
            assert result.json() == {"deleted": expected}
            assert not any(_rows(db, "one", "user:target").values())
            assert [_rows(db, *pair) for pair in others] == before
            assert [tuple(r) for r in db.execute("SELECT * FROM erasures")] == [
                ("one", 1)
            ]
        assert admin.delete(
            URL, params=dict(TARGET, kind="guest"), headers=ERASE
        ).json()["deleted"]
        assert db.execute("SELECT generation FROM erasures").fetchone()[0] == 2


def test_embedded_rollback_restores_every_table(populated):
    with closing(store.connect(populated)) as db:
        before = _rows(db, "one", "user:target")
        db.execute("BEGIN IMMEDIATE")
        assert engine.Engine().delete_profile(db, "one", TARGET) == {"deleted": True}
        assert not any(_rows(db, "one", "user:target").values())
        db.rollback()
        assert _rows(db, "one", "user:target") == before
        assert not db.execute("SELECT * FROM erasures").fetchall()


@pytest.mark.parametrize(
    "actor",
    [
        None,
        {},
        {"id": "a"},
        dict(TARGET, kind="bot"),
        dict(TARGET, id=1),
        dict(TARGET, id=""),
        dict(TARGET, extra=True),
    ],
)
def test_invalid_embedded_actor(actor):
    with pytest.raises(engine.Failure) as error:
        engine.validate_actor(actor)
    assert (error.value.status, error.value.code) == (400, "invalid_request")


def test_profile_scope_and_contract(admin, serving_api):
    op = admin.get("/openapi.json").json()["paths"][URL]["delete"]
    assert op["operationId"] == "deleteProfile"
    assert {
        p["name"] for p in op["parameters"] if p["required"] and p["in"] == "query"
    } == {"kind", "id"}
    for headers in ({}, {"Authorization": "Bearer invalid"}):
        response = admin.delete(URL, headers=headers)
        assert response.status_code == 401
        assert response.json()["code"] == "unauthenticated"
    # This client has all five original scopes.
    denied = serving_api[0].delete(URL, params=TARGET)
    assert denied.status_code == 403 and denied.json()["code"] == "forbidden"
    for query in (
        "id=a",
        "kind=user",
        "kind=user&id=",
        "kind=admin&id=a",
        "kind=user&kind=guest&id=a",
        "kind=user&id=a&id=b",
    ):
        invalid = admin.delete(f"{URL}?{query}", headers=ERASE)
        assert (
            invalid.status_code == 400 and invalid.json()["code"] == "invalid_request"
        )
    assert admin.delete(URL, params=TARGET, headers=ERASE).json() == {"deleted": False}


def test_busy_profile_store(admin, serving_api, monkeypatch):
    def connect(path):
        db = store.connect(path)
        db.execute("PRAGMA busy_timeout=1")
        return db

    monkeypatch.setattr(api, "connect", connect)
    with closing(store.connect(serving_api[1])) as db:
        db.execute("BEGIN IMMEDIATE")
        result = admin.delete(URL, params=TARGET, headers=ERASE)
        assert result.status_code == 503 and result.json()["code"] == "unavailable"


@pytest.mark.parametrize(
    "raw_id",
    [
        "seed/reader-1",
        "a//b/c",
        ".",
        "..",
        "../admin",
        "user?x=1&y=2#frag",
        "name with spaces",
        "user:colon",
        "用户-7",
        "+%2F",
        " ",
    ],
)
def test_delete_exotic_id(serving_api, admin, raw_id):
    actor = dict(TARGET, id=raw_id)
    _activity(serving_api, "A", actor, "1")
    result = admin.delete(URL, params=actor, headers=ERASE)
    assert result.status_code == 200 and result.json() == {"deleted": True}
    with closing(store.connect(serving_api[1])) as db:
        assert not any(_rows(db, "one", engine.actor_key(actor)).values())


@pytest.mark.parametrize("dry_run", [False, True])
def test_erasure_uses_indexed_point_lookups(tmp_path, dry_run):
    path = tmp_path / "schema.db"
    store.initialize(path)
    with closing(store.connect(path)) as db:
        sql = []
        db.set_trace_callback(sql.append)
        counts = engine._delete_actor(db, "one", "user:target", dry_run=dry_run)
        db.set_trace_callback(None)
        assert tuple(counts) == TABLES
        statements = [q for q in sql if q.startswith(("SELECT", "DELETE"))]
        for table, query in zip(TABLES, statements, strict=True):
            plan = [r[3] for r in db.execute("EXPLAIN QUERY PLAN " + query)]
            assert not any(step.startswith("SCAN ") for step in plan), plan
            key = "request_id=?" if table == "impressions" else "actor=?"
            assert any(
                step.startswith(f"SEARCH {table} ") and key in step for step in plan
            ), plan


def _report(path, capsys):
    args = [
        "report",
        "--db",
        str(path),
        "--app",
        "one",
        "--surface",
        "home",
        "--revision",
        "1",
    ]
    assert evaluate(args) == 0
    return json.loads(capsys.readouterr().out)


def test_cli_preview_vacuum_and_read_only_report(populated, capsys):
    def run(*flags):
        args = [
            "delete-profile",
            "--db",
            str(populated),
            "--app",
            "one",
            "--actor",
            "user:target",
            *flags,
        ]
        assert cli.main(args) == 0
        return json.loads(capsys.readouterr().out)

    with closing(store.connect(populated)) as db:
        rows = _rows(db, "one", "user:target")
        preview = run("--dry-run", "--vacuum")
        assert preview == {
            "dry_run": True,
            "vacuumed": False,
            "deleted": True,
            "app": "one",
            "actor": "user:target",
            "counts": {t: len(r) for t, r in rows.items()},
        }
        assert _rows(db, "one", "user:target") == rows
        assert not db.execute("SELECT * FROM erasures").fetchall()
    assert run("--vacuum") == dict(preview, dry_run=False, vacuumed=True)
    assert run("--dry-run") == dict(
        preview, deleted=False, counts=dict.fromkeys(TABLES, 0)
    )
    assert _report(populated, capsys)["decisions"] == 2


@pytest.mark.parametrize("bad", ["ada", "admin:ada", "user:", "guest:"])
def test_cli_rejects_unqualified_actor(tmp_path, bad):
    path = tmp_path / "unused.db"
    with pytest.raises(SystemExit) as error:
        cli.main(["delete-profile", "--db", str(path), "--app", "one", "--actor", bad])
    assert error.value.code == 2 and not path.exists()


def test_legacy_read_only_report_and_upgrade(populated, capsys):
    with closing(store.connect(populated)) as db:
        db.execute("DROP TABLE erasures")
        db.execute("BEGIN IMMEDIATE")
        assert maintenance.delete_profile(
            populated, app="one", actor="user:target", dry_run=True
        )["deleted"]
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='erasures'"
        ).fetchone()
    assert _report(populated, capsys)["decisions"] == 3
    store.initialize(populated)
    with closing(store.connect(populated)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        assert engine.delete_profile(db, "one", TARGET)["deleted"]
        assert db.execute("SELECT generation FROM erasures").fetchone()[0] == 1


def test_profile_reset_replay_and_late_feedback(serving_api, admin):
    client, path, _, _, request, env, event = serving_api

    def post(*rows):
        return client.post("/v1/events", json=dict(env, events=rows)).json()

    def audit(key):
        with closing(store.connect(path)) as db:
            return store.loads(
                db.execute(
                    "SELECT audit FROM decisions WHERE app='one' AND request_id=?",
                    (key,),
                ).fetchone()[0]
            )

    def twin_prior(record):
        return next(
            c["prior"] for c in record["candidates"] if c["document_id"] == "twin"
        )

    twin = {"revision": 1, "visibility": "public", "parts": [test_api.part("apple")]}
    assert client.put("/v1/documents/twin", json=twin).status_code == 200
    original = client.post("/v1/recommend", json=request).json()
    token = next(
        i["impression_token"] for i in original["items"] if i["document_id"] == "apple"
    )
    feedback = post(
        event("seen", "$visible", impression_token=token),
        event("open", "open"),
        event("hide", "hide", value=True, state_revision=1),
    )
    assert feedback["profile_revision"] == 2
    hidden = client.post(
        "/v1/recommend", json=dict(request, request_id="hidden")
    ).json()
    assert "apple" not in {item["document_id"] for item in hidden["items"]}
    assert twin_prior(audit("hidden")) < 0

    result = admin.delete(URL, params=request["actor"], headers=ERASE)
    assert result.json() == {"deleted": True}

    stale = client.post("/v1/recommend", json=dict(request, min_profile_revision=2))
    assert stale.status_code == 503
    assert stale.json()["code"] == "profile_watermark_unavailable"
    late = post(
        event("seen", "$visible", impression_token=token),
        event("save", "save", impression_token=token, value=True, state_revision=1),
    )
    assert len(late["results"]) == 2
    assert all(
        row["status"] == "rejected" and row["code"] == "invalid_attribution"
        for row in late["results"]
    )
    with closing(store.connect(path)) as db:
        assert not db.execute("SELECT 1 FROM profiles").fetchone()
        assert not db.execute("SELECT 1 FROM events").fetchone()

    fresh = client.post("/v1/recommend", json=request).json()
    assert fresh["decision_id"] != original["decision_id"]
    assert fresh["profile_revision"] == 0
    assert "apple" in {item["document_id"] for item in fresh["items"]}
    record = audit(request["request_id"])
    assert record["feed"]["first_feed"] is True
    assert record["feed"]["seen_count"] == record["feed"]["history_size"] == 0
    assert twin_prior(record) == 0
    organic = post(event("open", "open"))
    assert organic["results"][0]["status"] == "accepted"
    assert organic["profile_revision"] == 1


@pytest.mark.parametrize("scenario", ["hide", "popular", "other_app"])
def test_erasure_during_draw(serving_api, monkeypatch, scenario):
    client, path, now, policy, request, env, event = serving_api
    app = "two" if scenario == "other_app" else "one"
    target = request["actor"]
    core = engine.Engine()

    def visibility(db, namespace, actor):
        body = dict(request, actor=actor, request_id=actor["id"])
        prior = engine.Engine().recommend(db, namespace, body, now[0])
        token = next(
            i["impression_token"] for i in prior["items"] if i["document_id"] == "apple"
        )
        seen = event("seen", "$visible", impression_token=token)
        batch = dict(
            env, actor=actor, policy_revision=prior["policy_revision"], events=[seen]
        )
        result = engine.ingest(db, namespace, batch, {"events"}, now[0])
        assert result["results"][0]["status"] == "accepted"

    if scenario == "hide":
        hide = event("hide", "hide", value=True, state_revision=1)
        sent = client.post("/v1/events", json=dict(env, events=[hide]))
        assert sent.json()["profile_revision"] == 1
    else:
        with closing(store.connect(path)) as db, db:
            visibility(db, app, target)
            experiment = {"id": "pop", "control": "popular", "control_fraction": 1}
            engine.write_policy(
                db, "one", "home", dict(policy, revision=2, experiment=experiment)
            )
        request = dict(request, actor={"id": "reader", "kind": "user"})

    compute = core._compute_recommend
    reader = store.connect(path)
    attempts = []
    counts = []

    def race(state):
        assert reader.in_transaction == bool(attempts)
        decision = compute(state)
        attempts.append(decision.response)
        if scenario != "hide":
            counts.append({doc["id"]: doc["popularity"] for doc in state.docs})
        if len(attempts) == 1:
            with closing(store.connect(path)) as writer, writer:
                writer.execute("BEGIN IMMEDIATE")
                old_rowid = writer.execute("SELECT MAX(rowid) FROM events").fetchone()[
                    0
                ]
                assert engine.delete_profile(writer, app, target)["deleted"]
                if scenario == "other_app":
                    # The global rowid freed by app 'two' is reused by app 'one'.
                    visibility(writer, "one", {"kind": "user", "id": "other"})
                    rowid = writer.execute("SELECT rowid FROM events").fetchone()[0]
                    assert rowid == old_rowid
        return decision

    monkeypatch.setattr(core, "_compute_recommend", race)
    response = core.recommend_concurrent(lambda: reader, "one", request, now[0])
    assert len(attempts) == 2 and response == attempts[1]
    assert response["profile_revision"] == 0
    if scenario == "hide":
        assert attempts[0]["profile_revision"] == 1
        assert "apple" not in {item["document_id"] for item in attempts[0]["items"]}
        assert "apple" in {item["document_id"] for item in response["items"]}
    else:
        assert [c["apple"] for c in counts] == ([1, 0] if app == "one" else [0, 1])
        popular = attempts[0] if app == "one" else response
        assert popular["items"][0]["document_id"] == "apple"


@pytest.mark.parametrize("legacy", [False, True])
def test_manual_model_drops_personal_features_after_erasure(
    tmp_path, monkeypatch, legacy
):
    path = tmp_path / "manual.db"
    store.initialize(path)
    core = engine.Engine()
    with closing(store.connect(path)) as db, db:
        populate(db, core)
        meta = bandit.train(db, *SCOPE, 200, mode="personal")
        if legacy:
            # Manual models predating erasure had no reader registry.
            db.execute("DELETE FROM personal_readers")
            meta.pop("reader_allowlist")
            db.execute("UPDATE vw_versions SET diagnostics=?", (store.packed(meta),))
        bandit.promote(db, *SCOPE, 1)
        scoring = signals.score_pool
        observed = {}

        def record(ws, model, actor, shared, pool):
            observed[actor] = model["personal"]
            return scoring(ws, model, actor, shared, pool)

        monkeypatch.setattr(signals, "score_pool", record)
        body = request("reader-0", "before")
        core.recommend(db, "host", body, 210)
        assert observed["user:reader-0"]
        assert core.delete_profile(db, "host", body["actor"])["deleted"]
        core.recommend(db, "host", request("reader-0", "after"), 220)
        core.recommend(db, "host", request("reader-1", "other"), 220)
        assert observed == {"user:reader-0": False, "user:reader-1": True}
        assert audit(db, "after")["feed"]["reader_fallback"] == "shared"
        assert bandit.versions(db, *SCOPE)["versions"][0]["signals"]["personal"]


@pytest.fixture
def personal_fit(tmp_path):
    path = tmp_path / "personal.db"
    store.initialize(path)
    with closing(store.connect(path)) as db, db:
        populate(db, engine.Engine(), actors=30, repeats=18)
        baseline = bandit.train(db, *SCOPE, 150, mode="signals")
        assert baseline["status"] == "trained"
        db.execute(
            "UPDATE vw_versions SET diagnostics=?",
            (store.packed(dict(baseline, automatic=True, shared_version=1)),),
        )
        bandit._activate(db, SCOPE, 1)
    return path


def test_erasure_during_personal_fit_discards_candidate(personal_fit, monkeypatch):
    work = adaptive._work

    def race(*args):
        report, candidate = work(*args)
        assert "user:reader-0" in candidate[2]
        with closing(store.connect(personal_fit)) as writer, writer:
            writer.execute("BEGIN IMMEDIATE")
            assert engine.delete_profile(
                writer, "host", {"kind": "user", "id": "reader-0"}
            ) == {"deleted": True}
        return report, candidate

    monkeypatch.setattr(adaptive, "_work", race)
    with closing(store.connect(personal_fit)) as db, db:
        adaptive.step(db, SCOPE, 300)
        assert (
            db.execute("SELECT generation FROM erasures WHERE app='host'").fetchone()[0]
            == 1
        )
        assert db.execute("SELECT COUNT(*) FROM vw_versions").fetchone()[0] == 1
        assert not db.execute("SELECT 1 FROM personal_readers").fetchone()
        assert not rollout.running(db, SCOPE)
        assert rollout.state(db, SCOPE)["last_fit"] is None
        assert rollout.state(db, SCOPE)["lease"] is None

        def refit(*args):
            report, candidate = work(*args)
            assert "user:reader-0" not in candidate[2]
            # Even a stale allowlist must not restore an actor with no decisions.
            candidate[2].add("user:reader-0")
            return report, candidate

        monkeypatch.setattr(adaptive, "_work", refit)
        adaptive.step(db, SCOPE, 301)
        assert not rollout.supported(db, SCOPE, 2, "user:reader-0")
        assert rollout.supported(db, SCOPE, 2, "user:reader-1")


def test_erased_personal_reader_returns_to_shared_model(personal_fit):
    adaptive.tick(personal_fit, 300)
    core = engine.Engine()
    with closing(store.connect(personal_fit)) as db, db:
        assert rollout.supported(db, SCOPE, 2, "user:reader-0")
        db.execute("UPDATE adaptive_trials SET status='promoted'")
        bandit._activate(db, SCOPE, 2)
        body = request("reader-0", "before")
        core.recommend(db, "host", body, 310)
        assert "reader_fallback" not in audit(db, "before")["feed"]
        assert core.delete_profile(db, "host", body["actor"]) == {"deleted": True}
        core.recommend(db, "host", dict(body, request_id="after"), 320)
        assert audit(db, "after")["feed"]["reader_fallback"] == "shared"
        assert (
            db.execute(
                "SELECT vw_version FROM decisions WHERE request_id='after'"
            ).fetchone()[0]
            == 1
        )
        assert rollout.supported(db, SCOPE, 2, "user:reader-1")


def test_erasing_last_reader_does_not_open_personal_trial_to_everyone(personal_fit):
    adaptive.tick(personal_fit, 300)
    with closing(store.connect(personal_fit)) as db, db:
        assert rollout.running(db, SCOPE)["version"] == 2
        assert rollout.supported(db, SCOPE, 2, "user:reader-0")
        for i in range(30):
            engine.delete_profile(db, "host", {"kind": "user", "id": f"reader-{i}"})
        assert not db.execute("SELECT 1 FROM personal_readers").fetchone()
        engine.Engine().recommend(db, "host", request("reader-0", "fresh"), 310)
        assert "trial" not in audit(db, "fresh")["feed"]
        assert not db.execute("SELECT 1 FROM adaptive_actors").fetchone()


@pytest.mark.parametrize("size", [80, 500])
def test_erasure_preserves_randomized_trial_assessment(tmp_path, monkeypatch, size):
    # An 80-actor fixture needs balanced allocation to meet the 30-per-arm floor.
    if size == 80:
        monkeypatch.setattr(rollout, "TREATMENT", 0.5)
    path = tmp_path / "trial.db"
    store.initialize(path)
    core = engine.Engine()
    with closing(store.connect(path)) as db, db:
        populate(db, core, shared=True, repeats=12, actors=25)
    adaptive.tick(path, 300)
    with closing(store.connect(path)) as db, db:
        assert rollout.running(db, SCOPE)
        erase = {}
        for i in range(size):
            key = f"trial-{i}"
            body = request(key, key)
            item = core.recommend(db, "host", body, 310)["items"][0]
            arm = audit(db, key)["feed"]["trial"]["arm"]
            # Vary outcomes in both arms and mix linked and organic conversions.
            if (arm == "challenger") == (i % 5 == 0):
                continue
            event = {
                "event_id": key,
                "document_id": item["document_id"],
                "action": "goal",
                "status": "confirmed",
                "occurred_at": "1970-01-01T00:05:12Z",
                "occurrence_id": key,
                "occurrence_revision": 1,
            }
            if i % 2:
                event["impression_token"] = item["impression_token"]
            batch = {
                "actor": body["actor"],
                "surface": "home",
                "policy_revision": 1,
                "events": [event],
            }
            result = engine.ingest(db, "host", batch, {"events", "outcomes"}, 313)
            assert result["results"][0]["status"] == "accepted"
            erase[arm] = body["actor"]
        assert set(erase) == {"challenger", "control"}

    def erase_pair():
        with closing(store.connect(path)) as writer, writer:
            writer.execute("BEGIN IMMEDIATE")
            for actor in erase.values():
                assert engine.delete_profile(writer, "host", actor)["deleted"]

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
    end = 300 + rollout.DURATION + 10
    if size == 80:
        erase_pair()
    else:
        # Race a completed assessment using the production 10% rollout.
        work = adaptive._work

        def race(*args):
            result = work(*args)
            assert result[0]["stage"] in {"promoted", "rejected"}
            erase_pair()
            return result

        with monkeypatch.context() as patch, closing(store.connect(path)) as db:
            patch.setattr(adaptive, "_work", race)
            adaptive.step(db, SCOPE, end)
            assert rollout.running(db, SCOPE)
            assert not bandit._active(db, SCOPE)

    adaptive.tick(path, end)
    with closing(store.connect(path)) as db, db:
        trial = rollout.status(db, SCOPE)["trials"][0]
        assert trial["status"] in {"promoted", "rejected"}, trial
        result = trial["result"]
        assert not result.get("inconsistent")
        assert result["control_n"] + result["treatment_n"] == size - 2
