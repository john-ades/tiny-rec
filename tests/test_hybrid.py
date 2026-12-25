"""Exercise the public API with host-supplied vectors only."""

import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from tiny_rec import store
from tiny_rec.api import create_app

TOKEN = {"A": {"app": "app", "scopes": ["catalog", "policy", "recommend", "events"]}}
HEAD = {"Authorization": "Bearer A"}
D = {"type": "dense", "space_id": "photo", "vector": [1, 0, 0]}
S = {"type": "sparse", "space_id": "terms", "indices": [2**40, 5], "values": [1, 2]}
M = {"type": "multivector", "space_id": "tokens", "vectors": [[1, 0], [0, 1]]}
REQ = {
    "actor": {"id": "u", "kind": "guest"},
    "surface": "home",
    "eligibility": {"mode": "public"},
    "limit": 5,
    "request_id": "first",
}


def publish(c, doc, *parts, rev=1, visibility="public"):
    return c.put(
        "/v1/documents/" + doc,
        json={
            "revision": rev,
            "visibility": visibility,
            "parts": [dict(name=str(i), **p) for i, p in enumerate(parts)],
        },
    )


def policy(c, rev=1, **feed):
    return c.put(
        "/v1/surfaces/home/policy", json={"revision": rev, "actions": {}, "feed": feed}
    )


def read(path, req="first"):
    with closing(store.connect(path)) as db:
        return json.loads(
            db.execute(
                "SELECT audit FROM decisions WHERE request_id=?", (req,)
            ).fetchone()[0]
        )


@pytest.fixture
def api(tmp_path):
    path = tmp_path / "api.sqlite"
    with TestClient(create_app(path, TOKEN), headers=HEAD) as client:
        yield client, path


def test_mix(api):
    c, path = api
    assert publish(c, "combo", D, S, M).status_code == 200
    assert (
        policy(c, space_weights={"photo": 2, "terms": 1, "tokens": 1}).status_code
        == 200
    )
    assert publish(c, "other", dict(D, vector=[0, 1, 0])).status_code == 200
    body = dict(REQ, seed_vectors=[D, S, M])
    result = c.post("/v1/recommend", json=body)
    assert result.status_code == 200, result.text
    scores = {r["document_id"]: r["prior"] for r in read(path)["candidates"]}
    assert scores == pytest.approx({"combo": (3 + 5 / 6) / 4, "other": 0})
    with TestClient(create_app(path, TOKEN), headers=HEAD) as new:
        assert new.post("/v1/recommend", json=body).json() == result.json()
        assert (
            new.post("/v1/recommend", json=dict(body, seed_vectors=[S])).status_code
            == 409
        )
        assert (
            new.post("/v1/recommend", json=dict(REQ, request_id="new")).json()[
                "profile_revision"
            ]
            == 0
        )
        assert all(r["prior"] == 0 for r in read(path, "new")["candidates"])


@pytest.mark.parametrize("width", [1, 2, 128, 384, 768, 1024, 1536, 3072])
def test_width_and_space_isolation(api, width):
    c, path = api
    policy(c)
    seed = {"space_id": "any", "vector": [9.0] * width}
    assert publish(c, "match", seed).status_code == 200
    assert publish(c, "unknown", dict(seed, space_id="separate")).status_code == 200
    with TestClient(create_app(path, TOKEN), headers=HEAD) as new:
        new.post(
            "/v1/recommend", json=dict(REQ, seed_vectors=[seed])
        ).raise_for_status()
    audit = read(path)
    pool = {r["document_id"]: r for r in audit["candidates"]}
    assert pool["match"]["prior"] == pytest.approx(1, abs=1e-5)
    assert pool["unknown"]["prior"] == 0
    assert pool["unknown"]["unexpected"] is None
    assert audit["slots"][1]["comparable_pairs"] == 0
    assert audit["slots"][1]["adjacent_similarity"] is None
    assert audit["feed"]["eligible_clusters"] == 2
    from evals.metrics import diversity

    metrics = diversity(list(pool.values()), audit["slots"], audit["feed"], 2)
    assert metrics["pair_coverage"] == 0 and metrics["ild"] is None
    assert metrics["near_duplicate"] is None


@pytest.mark.parametrize(
    "invalid",
    [
        dict(D, vector=[]),
        dict(D, vector=[0, 0, 0]),
        dict(D, vector=[1, 0]),
        dict(D, vector=[True]),
        dict(S, indices=[1, 1]),
        dict(S, indices=[-1, 4]),
        dict(S, indices=[2**63, 1]),
        dict(S, values=[0, 0]),
        dict(S, indices=[1]),
        dict(S, values=[0, 1e200]),
        dict(S, space_id="photo"),
        dict(M, vectors=[[0, 0]]),
        dict(M, vectors=[[1, 2], [3]]),
        dict(M, vectors=[]),
        dict(M, vectors=[[1, 2, 3]]),
        dict(D, vectors=[[1]]),
        dict(D, type="mystery"),
        dict(D, space_id="__tiny_rec_legacy_384__"),
    ],
)
def test_invalid_part_rolls_back_everything(api, invalid):
    c, path = api
    assert publish(c, "a", D, S, M).status_code == 200
    extra = dict(D, space_id="should-never-register")
    assert publish(c, "a", extra, invalid, rev=2).status_code == 400
    with closing(store.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM embedding_spaces").fetchone()[0] == 3
        assert db.execute("SELECT generation FROM catalogs").fetchone()[0] == 1
        assert db.execute("SELECT revision FROM documents").fetchone()[0] == 1
    assert publish(c, "a", D, S, M).status_code == 200


def test_nonfinite_and_bad_queries(api):
    c, path = api
    policy(c)
    publish(c, "a", D)
    for seed in [dict(S), dict(D, vector=[1, 0]), dict(D, vector=[0, 0, 0])]:
        assert (
            c.post("/v1/recommend", json=dict(REQ, seed_vectors=[seed])).status_code
            == 400
        )
    assert (
        c.post(
            "/v1/recommend",
            content=json.dumps(
                dict(REQ, seed_vectors=[dict(D, vector=[float("nan")])])
            ),
        ).status_code
        == 400
    )
    for feed in [
        {"retrieval_mode": "cheap"},
        {"space_weights": {"photo": 0}},
        {"space_weights": {}},
    ]:
        assert policy(c, rev=2, **feed).status_code == 400
    with closing(store.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM decisions").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM feed_inventories").fetchone()[0] == 0


def test_sparse_postings_and_scoped_mask(api):
    c, path = api
    assert policy(c, space_weights={"terms": 1}).status_code == 200
    publish(c, "a", D, S, dict(S, indices=[5], values=[9]))
    publish(c, "b", D, dict(S, indices=[500], values=[8]))
    publish(c, "excluded", S, visibility="restricted")
    publish(c, "c", D)
    body = dict(REQ, seed_vectors=[S, D])
    c.post("/v1/recommend", json=body).raise_for_status()
    pool = {p["document_id"]: p for p in read(path)["candidates"]}
    assert pool.keys() == {"a", "b", "c"}
    assert pool["a"]["signals"]["terms"]["raw"] == 18
    assert pool["a"]["prior"] == pytest.approx(18 / 19)
    assert pool["b"]["signals"]["terms"]["raw"] == 0
    assert not pool["c"]["signals"] and pool["c"]["prior"] == 0
    assert publish(c, "a", D, rev=2).status_code == 200
    assert c.post("/v1/recommend", json=body).status_code == 409
    c.post("/v1/recommend", json=dict(body, request_id="after")).raise_for_status()
    assert not any(r["prior"] for r in read(path, "after")["candidates"])


def test_block_maxsim():
    import numpy as np

    from tiny_rec.vectors import maxsim, unit

    rng = np.random.default_rng(938)
    q = unit(rng.normal(size=(161, 12)))
    d = unit(rng.normal(size=(701, 12)))
    expected = sum(max(row @ d.T) for row in q)
    assert maxsim(q, d) == pytest.approx(expected, abs=1e-4)
    assert maxsim(d, q) != pytest.approx(expected)
    assert maxsim(q[:1], -q[:1]) == pytest.approx(-1)


def test_cascade_and_exact_and_direct(api):
    c, path = api
    policy(c, dense_first=False)
    for i in range(100):
        publish(
            c, str(i), dict(D, vector=[100 - i, i, 0]), dict(M, vectors=[[1, 0]])
        ).raise_for_status()
    publish(c, "late-only", M)
    publish(c, "restricted", D, S, M, visibility="restricted")
    for mode, seed in [("first", [D, M]), ("direct", [M]), ("exact", [D, M])]:
        if mode == "exact":
            policy(
                c, rev=2, retrieval_mode="exact", dense_first=False
            ).raise_for_status()
        c.post(
            "/v1/recommend", json=dict(REQ, request_id=mode, seed_vectors=seed)
        ).raise_for_status()
        audit = read(path, mode)
        n = audit["retrieval"]["scored"]["tokens"]
        if mode == "first":
            assert 65 <= n < 101
        else:
            assert n == 101
        assert "restricted" not in str(audit["candidates"])
        candidates = {p["document_id"]: p for p in audit["candidates"]}
        assert candidates["late-only"]["signals"]["tokens"]["raw"] == 2.0
        assert len(candidates) == 64
        assert all(
            p["signals"]["tokens"]["raw"] == 1
            for k, p in candidates.items()
            if k != "late-only"
        )


def test_legacy_upgrade(tmp_path):
    import numpy as np

    from tiny_rec import cli

    path = tmp_path / "old.sqlite"
    old = {
        "revision": 1,
        "visibility": "public",
        "parts": [{"name": "title", "text": "old article"}],
    }
    with closing(store.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE documents (app TEXT, id TEXT, revision INTEGER, fingerprint TEXT, body TEXT, vectors BLOB, length INTEGER, PRIMARY KEY(app,id))"
        )
        db.execute(
            "INSERT INTO documents VALUES ('app','a',1,?,?,?,2)",
            (
                store.digest(old),
                store.packed({"visibility": "public"}),
                np.eye(1, 384, dtype="<f4").tobytes(),
            ),
        )
    with TestClient(create_app(path, TOKEN), headers=HEAD) as c:
        assert c.put("/v1/documents/a", json=old).status_code == 200
        assert (
            c.put("/v1/documents/a", json=dict(old, revision=2)).json()["code"]
            == "vectors_required"
        )
        policy(c)
        p = dict(D, space_id="confirmed", vector=[1] + [0] * 383)
        publish(c, "b", p)
        body = dict(REQ, seed_vectors=[p])
        response = c.post("/v1/recommend", json=body).json()

        def scores(req):
            return {v["document_id"]: v["prior"] for v in read(path, req)["candidates"]}

        assert scores("first") == {"a": 0, "b": 1}
        for _ in range(2):
            assert (
                cli.main(
                    [
                        "claim-legacy",
                        "--app",
                        "app",
                        "--db",
                        str(path),
                        "--space-id",
                        "confirmed",
                    ]
                )
                == 0
            )
        assert c.post("/v1/recommend", json=body).json() == response
        c.post("/v1/recommend", json=dict(body, request_id="after")).raise_for_status()
        assert scores("after") == {"a": 1, "b": 1}
        assert scores("first") == {"a": 0, "b": 1}


def test_app_registry_restrictions_and_feedback(api):
    c, path = api
    with TestClient(
        create_app(path, {"B": {"app": "second", "scopes": ["catalog"]}}),
        headers={"Authorization": "Bearer B"},
    ) as other:
        assert publish(other, "b", dict(S, space_id="photo")).status_code == 200
    payload = {
        "revision": 1,
        "actions": {"dislike": {"kind": "state", "key": "no", "weight": -1}},
    }
    c.put("/v1/surfaces/home/policy", json=payload).raise_for_status()
    for doc in ["source", "same"]:
        publish(c, doc, D, S, M).raise_for_status()
    publish(c, "secret", D, S, M, visibility="restricted").raise_for_status()

    def post(key, state, rev):
        event = {
            "event_id": key,
            "document_id": "source",
            "action": "dislike",
            "value": state,
            "state_revision": rev,
            "occurred_at": "2026-01-01T00:00:00.000Z",
        }
        result = c.post(
            "/v1/events",
            json={
                "actor": REQ["actor"],
                "surface": "home",
                "policy_revision": 1,
                "events": [event],
            },
        ).json()
        assert result["results"][0]["status"] == "accepted"

    def prior(key):
        result = c.post(
            "/v1/recommend",
            json=dict(
                REQ,
                request_id=key,
                seed_document_ids=["secret"],
                eligibility={"mode": "allowlist", "document_ids": ["same"]},
            ),
        ).json()
        assert [v["document_id"] for v in result["items"]] == ["same"]
        return read(path, key)["candidates"][0]["prior"]

    assert prior("before") == 0
    post("reject", True, 1)
    assert prior("negative") == pytest.approx(-1)
    post("undo", False, 2)
    assert prior("restored") == 0
    post("again", True, 3)
    publish(c, "source", D, S, M, visibility="restricted", rev=2)
    assert prior("private") == 0


def test_vw_decision_inputs_are_immutable(api):
    from tiny_rec.ranking import _feature_lines

    c, path = api
    policy(c, dense_first=False)
    for i in range(9):
        publish(c, str(i), D, S, M)
    req = dict(REQ, limit=1, seed_vectors=[dict(D, vector=[3.1415926535, 1, 2]), M, S])
    c.post("/v1/recommend", json=req).raise_for_status()
    record = read(path)
    assert record["feature_version"] == 2
    assert "3.1415926535" not in json.dumps(record)
    lines = _feature_lines(record["candidates"], record["shared"])
    assert len(lines) == 10
    assert all("|r " in line and line.count("_sim:") == 3 for line in lines[1:])
    assert all(
        "|r " not in line
        for line in _feature_lines(record["candidates"], record["shared"], 1)
    )
    publish(c, "2", S, rev=2)
    old = read(path)
    assert old == record
    assert _feature_lines(old["candidates"], old["shared"]) == lines


def test_inferred_groups_use_only_active_spaces(api):
    c, path = api
    for i, x in enumerate([D, dict(D, vector=[0, 1, 0])]):
        publish(c, str(i), x, S, M)
    for rev, weights, count in [
        (1, {"terms": 1}, 1),
        (2, {"photo": 1}, 2),
        (3, {"terms": 1, "photo": 1, "tokens": 1}, 2),
        (4, {"terms": 99, "photo": 1}, 1),
    ]:
        policy(c, rev=rev, space_weights=weights, strict=True).raise_for_status()
        result = c.post("/v1/recommend", json=dict(REQ, request_id=str(rev))).json()
        assert len(result["items"]) == count
        assert read(path, str(rev))["feed"]["eligible_clusters"] == count


def test_dense_first_shadow_and_whole_request_fallback(api):
    c, path = api
    c.put(
        "/v1/surfaces/home/policy",
        json={
            "revision": 1,
            "actions": {"save": {"kind": "state", "key": "saved", "weight": 1}},
            "objective": {"action": "save", "window_seconds": 60},
        },
    ).raise_for_status()
    publish(c, "dense", dict(D, vector=[0, 1, 0]), S, M)
    publish(c, "lexical", S, M)
    publish(c, "private", D, visibility="restricted")
    body = dict(REQ, seed_vectors=[D, S, M])
    result = c.post("/v1/recommend", json=body).raise_for_status().json()
    audit = read(path)
    assert audit["retrieval"]["scored"] == {"photo": 1}
    assert all(row["prior"] == 0 for row in audit["candidates"])
    assert {r["document_id"] for r in audit["candidates"]} == {"dense", "lexical"}
    assert all(
        set(row["shadow_signals"]) == {"terms", "tokens"} for row in audit["candidates"]
    )
    assert not any("signals" in i for i in result["items"])
    c.post(
        "/v1/recommend",
        json=dict(
            body,
            request_id="fallback",
            eligibility={"mode": "allowlist", "document_ids": ["lexical"]},
        ),
    ).raise_for_status()
    fallback = read(path, "fallback")
    assert fallback["retrieval"]["scored"] == {"terms": 1, "tokens": 1}
    assert fallback["feed"]["strategy"] == "fallback"
    assert "shadow_signals" not in fallback["candidates"][0]
    policy(c, rev=2, dense_first=False).raise_for_status()
    assert c.post("/v1/recommend", json=body).json() == result
    assert read(path) == audit
    c.post("/v1/recommend", json=dict(body, request_id="hybrid")).raise_for_status()
    assert len(read(path, "hybrid")["retrieval"]["scored"]) == 3


def test_batched_late_scores_match_blocked():
    import numpy as np

    from tiny_rec import retrieval, vectors

    rng = np.random.default_rng(16)
    blocks = [
        vectors.Block("multivector", [vectors.unit(rng.normal(size=(5, 7)))])
        for _ in range(22)
    ]
    batch = [(vectors.unit(rng.normal(size=(n, 7))), 1) for n in [1, 4, 18]]
    expected = np.asarray(
        [[vectors.maxsim(q, b.rows[0]) for q, _ in batch] for b in blocks]
    )
    assert retrieval._matrix_scores(blocks, batch) == pytest.approx(expected, abs=1e-5)
