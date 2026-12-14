from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tiny_rec.api import create_app
from tiny_rec.engine import profile
from tiny_rec.store import connect


def part(text):
    return {
        "name": "title",
        "space_id": "test-space",
        "vector": np.eye(1, 384, k=len(text) % 10)[0].tolist(),
    }


@pytest.fixture
def api(tmp_path):
    now = [1700000100.0]
    creds = {
        "A": {
            "app": "one",
            "scopes": ["catalog", "policy", "events", "recommend", "outcomes"],
        },
        "weak": {"app": "one", "scopes": ["events"]},
        "B": {
            "app": "two",
            "scopes": ["catalog", "policy", "events", "recommend", "outcomes"],
        },
    }
    path = tmp_path / "rec.sqlite"
    c = TestClient(
        create_app(path, creds, lambda: now[0]),
        headers={"Authorization": "Bearer A"},
    )
    policy = {
        "revision": 1,
        "actions": {
            "open": {"kind": "observation", "weight": 0.1, "reducer": "presence"},
            "save": {"kind": "state", "key": "saved", "weight": 0.8},
            "hide": {"kind": "state", "key": "hidden", "weight": -1, "control": "hide"},
            "import": {"kind": "outcome", "weight": 1},
        },
        "objective": {"action": "import", "window_seconds": 86400},
    }
    for key in ("A", "B"):
        headers = {"Authorization": "Bearer " + key}
        assert (
            c.put("/v1/surfaces/home/policy", json=policy, headers=headers).status_code
            == 200
        )
        for doc, visibility in [
            ("apple", "public"),
            ("mint", "public"),
            ("secret", "restricted"),
        ]:
            assert (
                c.put(
                    "/v1/documents/" + doc,
                    json={
                        "revision": 1,
                        "parts": [part(doc)],
                        "visibility": visibility,
                    },
                    headers=headers,
                ).status_code
                == 200
            )
    actor = {"id": "u", "kind": "user"}
    req = {
        "actor": actor,
        "surface": "home",
        "request_id": "r1",
        "limit": 5,
        "eligibility": {"mode": "public"},
    }
    env = {"actor": actor, "surface": "home", "policy_revision": 1}

    def event(eid, action, **extra):
        return dict(
            event_id=eid,
            action=action,
            occurred_at=datetime.fromtimestamp(now[0], UTC).isoformat(),
            document_id="apple",
            **extra,
        )

    return c, path, now, policy, req, env, event


def test_positive_weight_filter_requires_state(api):
    c, _, _, policy, *_ = api
    url = "/v1/surfaces/home/policy"
    target = {**policy["objective"], "positive_weight_only": True}
    for action in ("import", "open", "save"):
        body = {**policy, "revision": 2, "objective": {**target, "action": action}}
        result = c.put(url, json=body)
        if action == "save":
            assert result.status_code == 200
        else:
            assert result.status_code == 400
            assert result.json()["code"] == "invalid_objective"


def test_contract_and_replay(api):
    c, _, _, _, req, env, event = api
    response = c.post("/v1/recommend", json=req).json()
    assert {d["document_id"] for d in response["items"]} == {"apple", "mint"}
    assert response == c.post("/v1/recommend", json=req).json()
    assert c.post("/v1/recommend", json={**req, "limit": 1}).status_code == 409
    token = next(
        i["impression_token"] for i in response["items"] if i["document_id"] == "apple"
    )
    events = [
        event("v", "$visible", impression_token=token),
        event("o", "open", impression_token=token),
        event("bad", "save", value=True),
    ]
    b = {**env, "events": events}
    assert [r["status"] for r in c.post("/v1/events", json=b).json()["results"]] == [
        "accepted",
        "accepted",
        "rejected",
    ]
    assert [r["status"] for r in c.post("/v1/events", json=b).json()["results"]] == [
        "duplicate",
        "duplicate",
        "rejected",
    ]
    assert (
        c.post(
            "/v1/events", json={**env, "events": [event("x", "$visible")]}
        ).status_code
        == 400
    )
    for x in ({**env, "actor": {"kind": "guest", "id": "u"}}, env):
        kw = {"headers": {"Authorization": "Bearer B"}} if x is env else {}
        res = c.post(
            "/v1/events",
            json={**x, "events": [{**events[0], "event_id": "new-token-check"}]},
            **kw,
        ).json()
        assert res["results"][0]["code"] == "invalid_attribution"
    hidden = {**env, "events": [event("hide", "hide", state_revision=1, value=True)]}
    h = c.post("/v1/events", json=hidden).json()
    assert h["profile_revision"] > 0
    assert c.post("/v1/recommend", json=req).status_code == 409
    assert [
        d["document_id"]
        for d in c.post(
            "/v1/recommend",
            json={
                **req,
                "request_id": "r2",
                "min_profile_revision": h["profile_revision"],
            },
        ).json()["items"]
    ] == ["mint"]
    assert (
        c.post(
            "/v1/recommend",
            json={**req, "request_id": "r3", "min_profile_revision": 500},
        ).status_code
        == 503
    )


def test_effective_weights_and_retractions(api):
    c, path, now, policy, _, env, event = api

    def post(*rows, token="A"):
        return c.post(
            "/v1/events",
            json={**env, "events": rows},
            headers={"Authorization": "Bearer " + token},
        ).json()["results"]

    def weight():
        db = connect(path)
        try:
            return profile(db, "one", "user:u", "home", policy, now[0])[0].get(
                "apple", 0
            )
        finally:
            db.close()

    assert post(event("1", "open", visit_id="a"))[0]["status"] == "accepted"
    assert weight() == 0.1
    post(event("2", "open", visit_id="b"))
    assert weight() == 0.1
    post(event("3", "save", value=True, state_revision=2))
    assert weight() == 0.8
    assert (
        post(event("4", "save", value=False, state_revision=1))[0]["status"]
        == "ignored"
    )
    post(event("5", "save", value=False, state_revision=3))
    assert weight() == 0.1
    oc = event(
        "6", "import", occurrence_id="I", status="confirmed", occurrence_revision=1
    )
    assert post(oc, token="weak")[0]["status"] == "rejected"
    post(oc)
    assert weight() == 1
    post(
        event(
            "7", "import", occurrence_id="I", status="retracted", occurrence_revision=2
        )
    )
    assert weight() == 0.1
    assert post({**oc, "value": 1})[0]["code"] == "event_id_conflict"


def test_atomic_publication_and_withdrawal(api):
    c, _, _, p, req, _, _ = api
    bad = {
        "revision": 2,
        "parts": [{"name": "p", "text": "FAIL"}],
        "visibility": "public",
    }
    assert c.put("/v1/documents/apple", json=bad).json()["code"] == "vectors_required"
    assert (
        c.put(
            "/v1/documents/apple",
            json={
                **bad,
                "parts": [{"name": "a", "vector": [0] * 384, "space_id": "bad"}],
            },
        ).status_code
        == 400
    )
    assert any(
        x["document_id"] == "apple"
        for x in c.post("/v1/recommend", json=req).json()["items"]
    )
    assert c.delete("/v1/documents/apple?revision=2").status_code == 200
    assert c.post("/v1/recommend", json=req).status_code == 409
    assert c.put("/v1/documents/apple", json={**bad, "revision": 1}).status_code == 409
    assert (
        c.put(
            "/v1/surfaces/home/policy",
            json={**p, "objective": {"action": "nonexistent", "window_seconds": 24}},
        ).status_code
        == 400
    )
    assert (
        c.post(
            "/v1/recommend",
            json={
                **req,
                "request_id": "z",
                "eligibility": {"mode": "allowlist", "document_ids": []},
            },
        ).json()["items"]
        == []
    )


def test_concurrent_decision_has_one_assignment(api):
    c, db, _, _, req, _, _ = api
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(
            ex.map(lambda _: c.post("/v1/recommend", json=req).json(), range(6))
        )
    assert all(x == results[0] for x in results)
    with connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM decisions").fetchone()[0] == 1


def test_onboarding_uses_public_sources_outside_feed_scope(api):
    c, path, _, _, req, env, event = api
    assert (
        c.post(
            "/v1/events",
            json={
                **env,
                "events": [event("signup", "save", state_revision=1, value=True)],
            },
        ).status_code
        == 200
    )
    # The onboarding example is public and absent from this request's display list.
    request = {
        **req,
        "eligibility": {"mode": "allowlist", "document_ids": ["mint", "secret"]},
    }
    recorded = c.post("/v1/recommend", json=request).json()
    assert {x["document_id"] for x in recorded["items"]} == {"mint", "secret"}
    import json
    from contextlib import closing

    # This fake encoder uses word length. Seed an exact vector match for a
    # candidate to ensure a private seed really influences ranking.
    rev2 = {
        "revision": 2,
        "visibility": "restricted",
        "parts": [part("cider")],
    }
    c.put("/v1/documents/mint", json=rev2)
    c.post("/v1/recommend", json={**request, "request_id": "r2"})
    with closing(connect(path)) as db:
        audit = json.loads(
            db.execute("SELECT audit FROM decisions WHERE request_id='r2'").fetchone()[
                0
            ]
        )
        scores = {x["document_id"]: x["prior"] for x in audit["candidates"]}
        assert scores["mint"] > scores["secret"]
    # Once the seed becomes restricted it no longer contributes outside authorization.
    c.put(
        "/v1/documents/apple",
        json={**rev2, "parts": [part("apple")]},
    )
    c.post("/v1/recommend", json={**request, "request_id": "r3"})
    with closing(connect(path)) as db:
        audit = json.loads(
            db.execute("SELECT audit FROM decisions WHERE request_id='r3'").fetchone()[
                0
            ]
        )
    assert max(d["prior"] for d in audit["candidates"]) <= 0.18 + 1e-8


def test_earlier_than_decision_does_not_erase_real_display(api):
    c, _, now, _, req, env, event = api
    item = next(
        i
        for i in c.post("/v1/recommend", json=req).json()["items"]
        if i["document_id"] == "apple"
    )
    now[0] -= 10
    bad = event("before", "$visible", impression_token=item["impression_token"])
    now[0] += 11
    real = event("after", "$visible", impression_token=item["impression_token"])
    rows = c.post("/v1/events", json={**env, "events": [bad, real]}).json()["results"]
    assert [r["status"] for r in rows] == ["rejected", "accepted"]
    assert rows[0]["code"] == "invalid_attribution"


def test_event_time_is_validated_before_any_writes(api):
    c, _, _, _, _, env, event = api
    valid = event("a", "open")
    bad = event("b", "open")
    for value in ("garbage", "2026-01-01T01:00:00", "2026-02-30T00:00:00Z"):
        bad["occurred_at"] = value
        assert (
            c.post("/v1/events", json={**env, "events": [valid, bad]}).status_code
            == 400
        )
    valid["occurred_at"] = valid["occurred_at"].replace("+00:00", "z")
    assert (
        c.post("/v1/events", json={**env, "events": [valid]}).json()["results"][0][
            "status"
        ]
        == "accepted"
    )


def test_feed_contract_defaults():
    from dataclasses import asdict

    from tiny_rec.api import CONTRACT
    from tiny_rec.feed import Settings

    fields = CONTRACT["components"]["schemas"]["PolicyWrite"]["properties"]["feed"][
        "properties"
    ]
    assert asdict(Settings()) == {k: v.get("default") for k, v in fields.items()}


def test_catalog_keeps_only_serving_inputs_and_replays_after_restart(api):
    import json
    from contextlib import closing

    c, path, _, _, req, _, _ = api
    doc = {
        "revision": 1,
        "visibility": "public",
        "metadata": {"cluster": "demo"},
        "parts": [
            part("Keep this in the host app"),
            {"name": "v", "vector": [1.0] * 384, "space_id": "test-space"},
        ],
    }
    url = "/v1/documents/mixed"
    assert c.put(url, json=doc).status_code == 200
    assert c.put(url, json=doc).status_code == 200
    assert c.put(url, json={**doc, "parts": doc["parts"][:1]}).status_code == 409
    with closing(connect(path)) as db:
        raw, size = db.execute(
            "SELECT body,length(vectors) FROM documents WHERE id='mixed'"
        ).fetchone()
        assert json.loads(raw) == {
            "visibility": "public",
            "metadata": {"cluster": "demo"},
        }
        assert size == 2 * 384 * 4
    feed = c.post("/v1/recommend", json=req).json()
    assert "mixed" in [i["document_id"] for i in feed["items"]]
    with TestClient(
        create_app(
            path,
            {"A": {"app": "one", "scopes": ["recommend"]}},
            lambda: 1700000101.0,
        )
    ) as client:
        assert (
            client.post(
                "/v1/recommend", headers={"Authorization": "Bearer A"}, json=req
            ).json()
            == feed
        )
