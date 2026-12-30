"""Release-readiness regression checks for engine bugs, storage pruning, and API hardening."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

import tiny_rec
from evals.ledger import evaluate as evaluate_ledger
from tiny_rec import bandit, cli, engine, maintenance, store
from tiny_rec.api import CONTRACT, create_app

CREDS = {
    "tok": {
        "app": "demo",
        "scopes": ["catalog", "policy", "recommend", "events", "outcomes"],
    }
}
HEADERS = {"Authorization": "Bearer tok"}


def test_hide_state_preserves_signed_preference_affinity(tmp_path):
    path = tmp_path / "hide.sqlite"
    now = [1_700_000_000.0]
    client = TestClient(create_app(path, CREDS, lambda: now[0]), headers=HEADERS)
    client.put(
        "/v1/surfaces/home/policy",
        json={
            "revision": 1,
            "actions": {
                "dislike_hide": {
                    "kind": "state",
                    "key": "disliked",
                    "weight": -1.0,
                    "control": "hide",
                },
                "bought_hide": {
                    "kind": "state",
                    "key": "bought",
                    "weight": 1.0,
                    "control": "hide",
                },
            },
            "feed": {"exploration": 0.0, "diverse": False},
        },
    ).raise_for_status()

    docs = {
        "bad-orig": [1.0, 0.0, 0.0],
        "bad-twin": [0.99, 0.14, 0.0],
        "good-orig": [0.0, 1.0, 0.0],
        "good-twin": [0.0, 0.99, 0.14],
        "neutral": [0.0, 0.0, 1.0],
    }
    for doc_id, vec in docs.items():
        client.put(
            f"/v1/documents/{doc_id}",
            json={
                "revision": 1,
                "visibility": "public",
                "parts": [{"name": "v", "space_id": "s", "vector": vec}],
            },
        ).raise_for_status()

    at = datetime.fromtimestamp(now[0], UTC).isoformat()
    client.post(
        "/v1/events",
        json={
            "actor": {"kind": "user", "id": "u1"},
            "surface": "home",
            "policy_revision": 1,
            "events": [
                {
                    "event_id": "e1",
                    "action": "dislike_hide",
                    "document_id": "bad-orig",
                    "occurred_at": at,
                    "value": True,
                    "state_revision": 1,
                },
                {
                    "event_id": "e2",
                    "action": "bought_hide",
                    "document_id": "good-orig",
                    "occurred_at": at,
                    "value": True,
                    "state_revision": 1,
                },
            ],
        },
    ).raise_for_status()

    rec = (
        client.post(
            "/v1/recommend",
            json={
                "request_id": "r-hide",
                "actor": {"kind": "user", "id": "u1"},
                "surface": "home",
                "limit": 5,
                "eligibility": {"mode": "public"},
            },
        )
        .raise_for_status()
        .json()
    )
    returned = [i["document_id"] for i in rec["items"]]
    assert "bad-orig" not in returned and "good-orig" not in returned
    assert returned[0] == "good-twin"

    with closing(store.connect(path)) as db:
        audit = store.loads(
            db.execute(
                "SELECT audit FROM decisions WHERE request_id='r-hide'"
            ).fetchone()[0]
        )
    priors = {c["document_id"]: c["prior"] for c in audit["candidates"]}
    assert priors["good-twin"] > 0.8
    assert priors["bad-twin"] < -0.8


def test_pre_arrival_tombstone_records_first_publication_timestamp(tmp_path):
    path = tmp_path / "tomb.sqlite"
    now = [1_000.0]
    client = TestClient(create_app(path, CREDS, lambda: now[0]), headers=HEADERS)
    client.put(
        "/v1/surfaces/home/policy", json={"revision": 1, "actions": {}}
    ).raise_for_status()

    client.delete("/v1/documents/future-doc?revision=1").raise_for_status()
    now[0] = 2_500.0
    client.put(
        "/v1/documents/future-doc",
        json={
            "revision": 2,
            "visibility": "public",
            "parts": [{"name": "v", "space_id": "s", "vector": [1.0, 0.0]}],
        },
    ).raise_for_status()
    now[0] = 5_000.0
    client.put(
        "/v1/documents/future-doc",
        json={
            "revision": 3,
            "visibility": "public",
            "parts": [{"name": "v", "space_id": "s", "vector": [0.0, 1.0]}],
        },
    ).raise_for_status()

    client.post(
        "/v1/recommend",
        json={
            "request_id": "r1",
            "actor": {"kind": "guest", "id": "g1"},
            "surface": "home",
            "limit": 1,
            "eligibility": {"mode": "public"},
        },
    ).raise_for_status()
    with closing(store.connect(path)) as db:
        born = db.execute(
            "SELECT created FROM published WHERE app='demo' AND id='future-doc'"
        ).fetchone()[0]
        audit = store.loads(
            db.execute("SELECT audit FROM decisions WHERE request_id='r1'").fetchone()[0]
        )
    assert born == 2_500.0
    assert audit["candidates"][0]["published"] == 2_500.0
    assert audit["candidates"][0]["fresh"] is True


def test_profile_compression_ignores_passive_displays_and_anchors_offline_returns(
    tmp_path,
):
    path = tmp_path / "compress.sqlite"
    store.initialize(path)
    svc = engine.Engine()
    with closing(store.connect(path)) as db, db:
        engine.write_policy(
            db,
            "demo",
            "home",
            {
                "revision": 1,
                "actions": {"save": {"kind": "state", "key": "saved", "weight": 1.0}},
                "feed": {"exploration": 0.0, "diverse": False, "prefer_unseen": False},
            },
        )
        # 7 orthogonal hobby items saved on Monday (t=10_000); user returns Friday (t=500_000).
        for i in range(8):
            vec = [float(j == i) for j in range(8)]
            svc.document(
                db,
                "demo",
                f"d{i}",
                1,
                {
                    "visibility": "public",
                    "parts": [{"name": "v", "space_id": "s", "vector": vec}],
                },
                now=100,
            )
        saves = [
            {
                "event_id": f"save-{i}",
                "action": "save",
                "document_id": f"d{i}",
                "value": True,
                "state_revision": 1,
                "occurred_at": datetime.fromtimestamp(10_000 + i, UTC).isoformat(),
            }
            for i in range(7)
        ]
        engine.ingest(
            db,
            "demo",
            {
                "actor": {"kind": "user", "id": "u1"},
                "surface": "home",
                "policy_revision": 1,
                "events": saves,
            },
            {"events"},
            10_010,
        )
        # Offline return 5 days later: all 7 Monday hobbies remain undecayed at weight 1.0.
        svc.recommend(
            db,
            "demo",
            {
                "request_id": "friday",
                "actor": {"kind": "user", "id": "u1"},
                "surface": "home",
                "limit": 8,
                "eligibility": {"mode": "public"},
            },
            500_000,
        )
        friday_audit = store.loads(
            db.execute(
                "SELECT audit FROM decisions WHERE request_id='friday'"
            ).fetchone()[0]
        )
        priors = {c["document_id"]: c["prior"] for c in friday_audit["candidates"]}
        for i in range(7):
            assert priors[f"d{i}"] == pytest.approx(1.0, abs=1e-4)

        # Now user saves d7 on Friday (t=600_000), while d0 only receives a passive $visible display at t=600_005.
        rec_for_token = svc.recommend(
            db,
            "demo",
            {
                "request_id": "for-tok",
                "actor": {"kind": "user", "id": "u1"},
                "surface": "home",
                "limit": 8,
                "eligibility": {"mode": "allowlist", "document_ids": ["d0"]},
            },
            600_000,
        )
        tok_d0 = rec_for_token["items"][0]["impression_token"]
        engine.ingest(
            db,
            "demo",
            {
                "actor": {"kind": "user", "id": "u1"},
                "surface": "home",
                "policy_revision": 1,
                "events": [
                    {
                        "event_id": "save-d7",
                        "action": "save",
                        "document_id": "d7",
                        "value": True,
                        "state_revision": 1,
                        "occurred_at": datetime.fromtimestamp(600_001, UTC).isoformat(),
                    },
                    {
                        "event_id": "vis-d0",
                        "action": "$visible",
                        "document_id": "d0",
                        "impression_token": tok_d0,
                        "occurred_at": datetime.fromtimestamp(600_005, UTC).isoformat(),
                    },
                ],
            },
            {"events"},
            600_006,
        )
        svc.recommend(
            db,
            "demo",
            {
                "request_id": "after-display",
                "actor": {"kind": "user", "id": "u1"},
                "surface": "home",
                "limit": 2,
                "eligibility": {"mode": "allowlist", "document_ids": ["d0", "d7"]},
            },
            600_010,
        )
        after_audit = store.loads(
            db.execute(
                "SELECT audit FROM decisions WHERE request_id='after-display'"
            ).fetchone()[0]
        )
        after_priors = {c["document_id"]: c["prior"] for c in after_audit["candidates"]}
        assert after_priors["d7"] > after_priors["d0"]


def test_startup_credentials_validation_version_and_cli_help(tmp_path, capsys):
    assert tiny_rec.__version__ == "1.0.0"
    assert CONTRACT["info"]["version"] == "1.0.0"
    assert tiny_rec.create_app is create_app
    assert tiny_rec.Engine is engine.Engine
    assert tiny_rec.Failure is engine.Failure

    path = tmp_path / "creds.sqlite"
    for bad in [
        {},
        [],
        {"": {"app": "demo", "scopes": ["recommend"]}},
        {"bad token": {"app": "demo", "scopes": ["recommend"]}},
        {"tok": {"scopes": ["recommend"]}},
        {"tok": {"app": "", "scopes": ["recommend"]}},
        {"tok": {"app": "demo"}},
        {"tok": {"app": "demo", "scopes": "events,outcomes"}},
        {"tok": {"app": "demo", "scopes": ["unknown_scope"]}},
    ]:
        with pytest.raises(ValueError):
            create_app(path, bad)

    with pytest.raises(SystemExit) as ver_exc:
        cli.main(["--version"])
    assert ver_exc.value.code == 0
    assert "tiny-rec 1.0.0" in capsys.readouterr().out

    with pytest.raises(SystemExit) as help_exc:
        cli.main(["--help"])
    assert help_exc.value.code == 0
    help_out = capsys.readouterr().out
    for sub in ("train", "versions", "rollback", "promote", "prune"):
        assert sub in help_out

    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"tok": {"app": "demo", "scopes": "events"}}')
    with pytest.raises(SystemExit) as bad_cli:
        cli.main(["serve", "--db", str(path), "--credentials", str(bad_file)])
    assert bad_cli.value.code == 2


def test_payload_size_limit_recommend_limit_bound_and_sqlite_lock_503(
    tmp_path, monkeypatch
):
    path = tmp_path / "hardened.sqlite"
    app = create_app(path, CREDS, max_body_bytes=512)
    anon = TestClient(app)
    health_ok = anon.get("/healthz")
    assert health_ok.status_code == 200
    assert health_ok.json() == {"status": "ok"}
    assert "/healthz" not in anon.get("/openapi.json").json()["paths"]
    client = TestClient(app, headers=HEADERS)
    client.put(
        "/v1/surfaces/home/policy", json={"revision": 1, "actions": {}}
    ).raise_for_status()

    oversized = json.dumps(
        {
            "revision": 1,
            "visibility": "public",
            "metadata": {"pad": "x" * 600},
            "parts": [{"name": "v", "space_id": "s", "vector": [1.0, 0.0]}],
        }
    ).encode()
    res_cl = client.put(
        "/v1/documents/big",
        content=oversized,
        headers={**HEADERS, "Content-Type": "application/json"},
    )
    assert res_cl.status_code == 400
    assert res_cl.json()["code"] == "payload_too_large"

    def chunked():
        yield oversized[:200]
        yield oversized[200:]

    res_stream = client.put(
        "/v1/documents/big-stream",
        content=chunked(),
        headers={**HEADERS, "Content-Type": "application/json"},
    )
    assert res_stream.status_code == 400
    assert res_stream.json()["code"] == "payload_too_large"

    res_limit = client.post(
        "/v1/recommend",
        json={
            "request_id": "too-many",
            "actor": {"kind": "guest", "id": "g"},
            "surface": "home",
            "limit": 1001,
            "eligibility": {"mode": "public"},
        },
    )
    assert res_limit.status_code == 400
    assert res_limit.json()["code"] == "invalid_request"

    def locked_connect(_):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("tiny_rec.api.connect", locked_connect)
    res_busy = client.post(
        "/v1/recommend",
        json={
            "request_id": "busy",
            "actor": {"kind": "guest", "id": "g"},
            "surface": "home",
            "limit": 5,
            "eligibility": {"mode": "public"},
        },
    )
    assert res_busy.status_code == 503
    assert res_busy.json()["code"] == "unavailable"
    health_busy = anon.get("/healthz")
    assert health_busy.status_code == 503
    assert health_busy.json()["code"] == "unavailable"


def test_prune_protects_active_windows_compacts_audits_and_cleans_inventories(
    tmp_path, capsys
):
    path = tmp_path / "prune.sqlite"
    store.initialize(path)
    svc = engine.Engine()
    with closing(store.connect(path)) as db, db:
        engine.write_policy(
            db,
            "demo",
            "home",
            {
                "revision": 1,
                "actions": {"save": {"kind": "state", "key": "saved", "weight": 1}},
                "objective": {"action": "save", "window_seconds": 3 * 86400},
            },
        )
        for i in range(4):
            svc.document(
                db,
                "demo",
                f"doc-{i}",
                1,
                {
                    "visibility": "public",
                    "parts": [
                        {
                            "name": "v",
                            "space_id": "s",
                            "vector": [float(j == i) for j in range(4)],
                        }
                    ],
                },
                now=10,
            )
        db.execute("INSERT INTO coverage VALUES ('demo','home',0,2000000)")

        # 1. Expired decision at t=1_000 on an allowlist subset (creates distinct inventory)
        svc.recommend(
            db,
            "demo",
            {
                "request_id": "old-expired",
                "actor": {"kind": "user", "id": "u-old"},
                "surface": "home",
                "limit": 2,
                "eligibility": {"mode": "allowlist", "document_ids": ["doc-0", "doc-1"]},
            },
            1_000,
        )
        # 2. Retained >24h decision at t=800_000 (within 5-day retention at now=1_000_000, outside 24h TTL)
        mid = svc.recommend(
            db,
            "demo",
            {
                "request_id": "retained-mid",
                "actor": {"kind": "user", "id": "u-mid"},
                "surface": "home",
                "limit": 2,
                "eligibility": {"mode": "public"},
            },
            800_000,
        )
        engine.ingest(
            db,
            "demo",
            {
                "actor": {"kind": "user", "id": "u-mid"},
                "surface": "home",
                "policy_revision": 1,
                "events": [
                    {
                        "event_id": "vis-mid",
                        "action": "$visible",
                        "document_id": mid["items"][0]["document_id"],
                        "impression_token": mid["items"][0]["impression_token"],
                        "occurred_at": datetime.fromtimestamp(800_001, UTC).isoformat(),
                    }
                ],
            },
            {"events"},
            800_002,
        )
        # 3. Fresh <24h decision at t=990_000 (must keep uncompressed text + replayable)
        fresh_req = {
            "request_id": "fresh-24h",
            "actor": {"kind": "user", "id": "u-fresh"},
            "surface": "home",
            "limit": 2,
            "eligibility": {"mode": "public"},
        }
        fresh_res = svc.recommend(db, "demo", fresh_req, 990_000)

        # 4. Old decision on another surface protected by a running adaptive trial
        engine.write_policy(
            db,
            "demo",
            "trial-surf",
            {
                "revision": 1,
                "actions": {"save": {"kind": "state", "key": "saved", "weight": 1}},
                "objective": {"action": "save", "window_seconds": 60},
            },
        )
        svc.recommend(
            db,
            "demo",
            {
                "request_id": "trial-protected",
                "actor": {"kind": "user", "id": "u-trial"},
                "surface": "trial-surf",
                "limit": 2,
                "eligibility": {"mode": "public"},
            },
            2_000,
        )
        db.execute(
            """INSERT INTO adaptive_trials(app,surface,policy_revision,version,parent,logistic,started,ends,horizon,status)
               VALUES ('demo','trial-surf',1,1,0,0,1500,900000,60,'running')"""
        )

    with pytest.raises(ValueError, match="Retention"):
        maintenance.prune(path, now=1_000_000, retention_seconds=3600)

    dry = maintenance.prune(
        path,
        now=1_000_000,
        retention_seconds=5 * 86400,
        compact_audits=True,
        dry_run=True,
    )
    assert dry["decisions_deleted"] == 1
    assert dry["impressions_deleted"] == 2
    assert dry["inventories_deleted"] == 1
    assert dry["audits_compacted"] == 2
    assert dry["protected_decisions"] == 1

    capsys.readouterr()
    assert (
        cli.main(
            [
                "prune",
                "--db",
                str(path),
                "--retention-days",
                "5",
                "--as-of",
                "1000000",
                "--compact-audits",
                "--vacuum",
            ]
        )
        == 0
    )
    applied = json.loads(capsys.readouterr().out)
    assert applied["decisions_deleted"] == 1
    assert applied["inventories_deleted"] == 1
    assert applied["audits_compacted"] == 2
    assert applied["vacuumed"] is True

    with closing(store.connect(path)) as db:
        remaining = dict(
            db.execute(
                "SELECT request_id, typeof(audit) FROM decisions"
            ).fetchall()
        )
        assert remaining == {
            "retained-mid": "blob",
            "fresh-24h": "text",
            "trial-protected": "blob",
        }
        assert db.execute("SELECT COUNT(*) FROM feed_inventories").fetchone()[0] == 1
        # Replay within 24h TTL still works identically.
        assert svc.recommend(db, "demo", fresh_req, 995_000) == fresh_res
        # Bandit reward extraction and offline ledger evaluation read compacted blob audits seamlessly.
        records, _ = bandit._rewards(db, ("demo", "home", 1), 1_100_000)
        assert len(records) == 1
        report = evaluate_ledger(db, ("demo", "home", 1), 1_100_000)
        assert report["decisions"] == 2

    assert (
        cli.main(
            [
                "inspect",
                "--db",
                str(path),
                "--app",
                "demo",
                "--surface",
                "home",
                "--revision",
                "1",
                "--request-id",
                "retained-mid",
            ]
        )
        == 0
    )
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["response"]["items"] == mid["items"]
    assert len(inspected["audit"]["candidates"]) == 4
