"""Catalog graph writes, revision ownership and public metadata filters."""

from contextlib import closing
from datetime import UTC, datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tiny_rec import engine, feed, maintenance, store, vectors
from tiny_rec.api import create_app, validator

NOW = 1_700_000_000.0
CREDS = {
    "writer": {"app": "app", "scopes": ["catalog", "policy", "recommend", "events"]},
    "viewer": {"app": "app", "scopes": ["recommend"]},
    "other": {"app": "other", "scopes": ["catalog"]},
}
DENSE = {"name": "v", "space_id": "d", "vector": [1, 0]}
GRAPH = {"name": "g", "space_id": "g", "type": "graph", "edges": []}
EDGE = {"source_id": "movie", "target_id": "actor", "revision": 1}
REQUEST = {
    "request_id": "first",
    "actor": {"kind": "user", "id": "alice"},
    "surface": "home",
    "limit": 10,
    "eligibility": {"mode": "public"},
}


@pytest.fixture
def api(tmp_path):
    path = tmp_path / "graph.sqlite"
    app = create_app(path, CREDS, lambda: NOW)
    with (
        TestClient(app, headers={"Authorization": "Bearer writer"}) as client,
        closing(store.connect(path)) as db,
    ):
        yield client, db, path


def publish(client, doc, *parts, rev=1, visibility="public", **metadata):
    return client.put(
        "/v1/documents/" + doc,
        json={
            "revision": rev,
            "parts": parts,
            "visibility": visibility,
            "metadata": metadata,
        },
    )


def batch(*edges, space="g"):
    return {"space_id": space, "edges": list(edges)}


def setup_policy(client):
    client.put(
        "/v1/surfaces/home/policy",
        json={
            "revision": 1,
            "actions": {
                "hide": {
                    "kind": "state",
                    "key": "hidden",
                    "control": "hide",
                    "weight": 0,
                },
            },
        },
    ).raise_for_status()


def audit(db, key):
    row = db.execute(
        "SELECT audit FROM decisions WHERE request_id=?", (key,)
    ).fetchone()
    return store.loads(row[0])


def test_catalog_scope_and_app_isolation(api):
    client, db, _ = api
    for token, status in [("", 401), ("Bearer viewer", 403), ("Bearer other", 200)]:
        result = client.post(
            "/v1/edges", headers={"Authorization": token}, json=batch(EDGE)
        )
        assert result.status_code == status
    assert db.execute("SELECT app FROM graph_edges").fetchone()[0] == "other"
    sparse = {
        "name": "s",
        "space_id": "s",
        "type": "sparse",
        "indices": [1],
        "values": [2],
    }
    publish(client, "movie", dict(DENSE, space_id="g"), sparse).raise_for_status()
    for space in ["g", "s", vectors.LEGACY]:
        result = client.post("/v1/edges", json=batch(EDGE, space=space))
        assert (
            result.status_code == 400 and result.json()["code"] == "incompatible_space"
        )
    client.post("/v1/edges", json=batch(EDGE, space="new")).raise_for_status()
    for part in (DENSE, sparse):
        result = publish(client, "bad", dict(part, space_id="new"))
        assert (
            result.status_code == 400 and result.json()["code"] == "incompatible_space"
        )


@pytest.mark.parametrize(
    "edge",
    [
        {"source_id": "m", "revision": 1, "targets": []},
        dict(EDGE, target_id="movie"),
        dict(EDGE, weight=0),
        dict(EDGE, weight=1e-60),
        dict(EDGE, weight=101),
        dict(EDGE, reverse_weight=-1),
        dict(EDGE, deleted=True, weight=1),
        dict(EDGE, targets=["x"]),
        {"source_id": "movie", "revision": 2, "targets": ["y", "already"]},
    ],
)
def test_invalid_edge_aborts_batch(api, edge):
    client, db, _ = api
    result = client.post("/v1/edges", json=batch(dict(EDGE, target_id="already"), edge))
    assert result.status_code == 400 and result.json()["code"] == "invalid_edge"
    for table in ("graph_edges", "graph_changes", "embedding_spaces", "catalogs"):
        assert not db.execute(f"SELECT 1 FROM {table}").fetchone()


def test_expansion_replay_conflicts_and_edge_tombstones(api):
    client, db, _ = api
    targets = ["a", "b", "c"]
    item = {"source_id": "movie", "targets": targets, "weight": 1.1, "revision": 2}
    first = client.post("/v1/edges", json=batch(item)).raise_for_status().json()
    validator("EdgeBatchResponse").validate(first)
    assert first == {"space_id": "g", "applied": 3, "unchanged": 0}
    assert not db.execute("SELECT 1 FROM documents").fetchone()
    assert tuple(db.execute("SELECT kind,width FROM embedding_spaces").fetchone()) == (
        "graph",
        0,
    )
    assert tuple(
        db.execute("SELECT generation,id FROM catalog_changes").fetchone()
    ) == (1, "\x00edges")
    assert [
        tuple(row)
        for row in db.execute(
            "SELECT generation,relation,target_id FROM graph_changes ORDER BY target_id"
        )
    ] == [(1, "related", key) for key in targets]

    # Canonical revisions are per triple, independent of expansion order and defaults.
    w = float(np.float32(1.1))
    replay = [
        dict(
            EDGE,
            target_id=k,
            revision=2,
            relation="related",
            weight=w,
            reverse_weight=w,
        )
        for k in reversed(targets)
    ]
    assert client.post("/v1/edges", json=batch(*replay)).json() == dict(
        first, applied=0, unchanged=3
    )
    for rev in (1, 2):
        conflict = dict(EDGE, target_id="b", revision=rev)
        result = client.post("/v1/edges", json=batch(EDGE, conflict))
        assert (
            result.status_code == 409 and result.json()["code"] == "revision_conflict"
        )
        # Embedded callers can catch the same error without rolling back other work.
        with db:
            db.execute("BEGIN IMMEDIATE")
            with pytest.raises(engine.Failure) as exc:
                engine.Engine().edges(db, "app", batch(EDGE, conflict))
            assert exc.value.status == 409
    assert db.execute("SELECT generation FROM catalogs").fetchone()[0] == 1
    assert db.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0] == 3
    deleted = dict(EDGE, target_id="a", revision=3, deleted=True)
    assert client.post("/v1/edges", json=batch(deleted)).json()["applied"] == 1
    assert client.post("/v1/edges", json=batch(deleted)).json()["unchanged"] == 1
    assert client.post("/v1/edges", json=batch(item)).status_code == 409
    assert tuple(
        db.execute(
            "SELECT revision,alive,weight,reverse_weight FROM graph_edges WHERE target_id='a'"
        ).fetchone()
    ) == (3, 0, 0, 0)
    assert db.execute("SELECT generation FROM catalogs").fetchone()[0] == 2


@pytest.mark.parametrize("sweep", ["edge", "withdraw"])
def test_tombstone_clock_and_app_scoped_automatic_sweep(tmp_path, sweep):
    path = tmp_path / "clock.sqlite"
    now = [1000.0]
    core = engine.Engine()
    app = create_app(path, CREDS, lambda: now[0])
    with (
        TestClient(app, headers={"Authorization": "Bearer writer"}) as client,
        closing(store.connect(path)) as db,
    ):
        tombstone = dict(EDGE, revision=2, deleted=True)
        deleted = batch(tombstone, dict(tombstone, target_id="revive"))
        client.post("/v1/edges", json=deleted).raise_for_status()
        with db:
            core.edges(db, "other", deleted, now=now[0])
        now[0] += 29 * 86400
        replay = client.post("/v1/edges", json=deleted).raise_for_status().json()
        assert replay["unchanged"] == 2
        stale = client.post("/v1/edges", json=batch(EDGE))
        assert stale.status_code == 409 and stale.json()["code"] == "revision_conflict"
        client.post(
            "/v1/edges",
            json=batch(
                dict(EDGE, target_id="revive", revision=3),
                dict(tombstone, target_id="recent"),
            ),
        ).raise_for_status()
        inline = dict(GRAPH, edges=[{"relation": "cast", "target_id": "extra"}])
        publish(client, "movie", inline).raise_for_status()
        assert (
            db.execute(
                "SELECT COUNT(*) FROM graph_edges WHERE alive=1 AND deleted_at IS NULL"
            ).fetchone()[0]
            == 2
        )

        def advance(start, end):
            with db:
                for revision in range(start, end + 1):
                    core.document(db, "app", "filler", revision, None, now=now[0])
            assert (
                db.execute(
                    "SELECT generation FROM catalogs WHERE app='app'"
                ).fetchone()[0]
                == end
            )

        retained = (
            "SELECT deleted_at FROM graph_edges WHERE app='app' AND target_id='actor'"
        )
        advance(4, 256)
        assert db.execute(retained).fetchone()[0] == 1000
        now[0] += 86401
        advance(257, 511)
        assert db.execute(retained).fetchone()[0] == 1000
        if sweep == "edge":
            client.post(
                "/v1/edges", json=batch(dict(EDGE, target_id="new"))
            ).raise_for_status()
        else:
            client.delete("/v1/documents/filler?revision=512").raise_for_status()
        assert not db.execute(retained).fetchone()
        assert (
            db.execute(
                "SELECT target_id FROM graph_edges WHERE app='app' AND alive=0"
            ).fetchone()[0]
            == "recent"
        )
        assert (
            db.execute(
                "SELECT COUNT(*) FROM graph_edges WHERE app='other' AND alive=0"
            ).fetchone()[0]
            == 2
        )
        # After collection, the removed revision no longer rejects old deliveries.
        assert client.post("/v1/edges", json=batch(EDGE)).json()["applied"] == 1


def test_upgrade_legacy_edges_without_resetting_new_timestamps(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with closing(store.connect(path)) as db, db:
        db.execute("""CREATE TABLE graph_edges (
            app TEXT,space TEXT,source_id TEXT,relation TEXT,target_id TEXT,
            revision INTEGER,fingerprint TEXT,weight REAL,reverse_weight REAL,
            alive INTEGER,origin TEXT DEFAULT 'edge',
            PRIMARY KEY(app,space,source_id,relation,target_id))""")
        db.executemany(
            """INSERT INTO graph_edges VALUES
               ('app','g','movie','related',?,1,'old',?,?,?,'edge')""",
            [("live", 1, 1, 1), ("gone", 0, 0, 0)],
        )
    store.initialize(path)
    with closing(store.connect(path)) as db, db:
        engine.Engine().edges(db, "app", batch(dict(EDGE, deleted=True)), now=1000)
    store.initialize(path)
    with closing(store.connect(path)) as db:
        assert dict(db.execute("SELECT target_id,deleted_at FROM graph_edges")) == {
            "live": None,
            "gone": 0.0,
            "actor": 1000.0,
        }
        assert any(
            row["name"] == "idx_graph_edges_tombstones" and row["partial"]
            for row in db.execute("PRAGMA index_list(graph_edges)")
        )


def test_inline_edges_replace_only_document_owned_rows(api):
    client, db, _ = api
    publish(client, "movie", DENSE).raise_for_status()
    external = dict(EDGE, relation="cast", revision=10, reverse_weight=0)
    client.post("/v1/edges", json=batch(external)).raise_for_status()
    updated = dict(DENSE, vector=[0, 1])
    publish(client, "movie", updated, rev=2).raise_for_status()
    stored = "SELECT vectors,vector_layout FROM documents WHERE id='movie'"
    before = tuple(db.execute(stored).fetchone())
    inline = dict(GRAPH, edges=[{"relation": "cast", "targets": ["actor", "a", "b"]}])
    publish(client, "movie", inline, updated, rev=3).raise_for_status()
    assert tuple(db.execute(stored).fetchone()) == before
    rows = "SELECT target_id,origin,revision,reverse_weight FROM graph_edges ORDER BY target_id"
    assert [tuple(row) for row in db.execute(rows)] == [
        ("a", "doc", 3, 1),
        ("actor", "edge", 10, 0),
        ("b", "doc", 3, 1),
    ]
    replacement = dict(
        GRAPH, edges=[{"relation": "cast", "target_id": "b", "weight": 2}]
    )
    publish(client, "movie", replacement, rev=4).raise_for_status()
    assert tuple(db.execute(stored).fetchone()) == (b"", "[]")
    assert [tuple(row) for row in db.execute(rows)] == [
        ("actor", "edge", 10, 0),
        ("b", "doc", 4, 2),
    ]
    client.delete("/v1/documents/movie?revision=5").raise_for_status()
    assert [tuple(row) for row in db.execute(rows)] == [("actor", "edge", 10, 0)]
    assert [
        tuple(row)
        for row in db.execute(
            "SELECT generation,target_id FROM graph_changes ORDER BY generation,target_id"
        )
    ] == [(2, "actor"), (4, "a"), (4, "b"), (5, "a"), (5, "b"), (6, "b")]


def test_claim_legacy_invalidates_both_journals_only_for_changed_app(api):
    client, db, path = api
    for name in ("writer", "other"):
        client.post(
            "/v1/edges", headers={"Authorization": "Bearer " + name}, json=batch(EDGE)
        ).raise_for_status()
    store.initialize(path)
    with db:
        db.execute(
            """INSERT INTO documents (app,id,revision,fingerprint,body,vectors,length)
               VALUES ('app','old',1,'original','{}',?,0)""",
            (np.ones(384, dtype="<f4").tobytes(),),
        )
        assert vectors.claim_legacy(db, "app", "legacy-v1") == 1
    for table in ("catalog_changes", "graph_changes"):
        assert [row[0] for row in db.execute(f"SELECT app FROM {table}")] == ["other"]
    assert db.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0] == 2


def test_graph_documents_and_ephemeral_vectors(api):
    client, db, _ = api
    setup_policy(client)
    loop = dict(GRAPH, edges=[{"relation": "cast", "target_id": "movie"}])
    assert publish(client, "movie", DENSE, loop).status_code == 400
    assert not db.execute("SELECT 1 FROM embedding_spaces").fetchone()
    publish(client, "genre:noir", GRAPH).raise_for_status()
    assert not db.execute("SELECT 1 FROM graph_edges").fetchone()
    result = client.post("/v1/recommend", json=dict(REQUEST, seed_vectors=[GRAPH]))
    assert result.status_code == 400
    assert result.json()["code"] in {"invalid_vector", "invalid_edge"}
    assert not db.execute("SELECT 1 FROM decisions").fetchone()
    seed = dict(
        GRAPH,
        edges=[
            {"relation": "cast", "targets": ["a", "b"], "weight": 2},
            {"relation": "crew", "target_id": "a", "reverse_weight": 0},
        ],
    )
    block = vectors.parse([seed], is_seed=True)["g"]
    assert (
        block.kind == "graph" and block.width == 0 and block.rows == [{"a": 3, "b": 2}]
    )
    result = (
        client.post("/v1/recommend", json=dict(REQUEST, seed_vectors=[seed]))
        .raise_for_status()
        .json()
    )
    assert [item["document_id"] for item in result["items"]] == ["genre:noir"]
    assert audit(db, "first")["query_counts"] == {"g": 1}
    assert not db.execute("SELECT 1 FROM graph_edges").fetchone()


def test_tagged_inventory_seeds_hidden_replay_and_pruning(api):
    client, db, path = api
    setup_policy(client)
    publish(client, "actor", DENSE, kind="actor", region="us").raise_for_status()
    publish(client, "a", DENSE, kind="movie", region=["ca", "us"]).raise_for_status()
    publish(client, "b", DENSE, kind="movie", region="uk").raise_for_status()
    publish(client, "c", DENSE, kind="movie", region="fr").raise_for_status()
    publish(
        client, "private", DENSE, visibility="restricted", kind="movie", region="us"
    ).raise_for_status()
    tags = {"kind": ["movie"], "region": ["us", "uk"]}
    body = dict(
        REQUEST,
        seed_document_ids=["actor"],
        eligibility={"mode": "public", "tags": tags},
    )

    def draw(request, expected):
        response = client.post("/v1/recommend", json=request).raise_for_status().json()
        assert {item["document_id"] for item in response["items"]} == expected
        assert all("via_document_id" not in item for item in response["items"])
        record = audit(db, request["request_id"])
        key = record["feed"]["inventory"]
        assert set(feed.load_inventory(db, "app", key)) == expected
        return key

    movies = draw(body, {"a", "b"})
    # A public seed excluded by the display filter must still supply its affinity.
    assert [
        item["prior"] for item in audit(db, "first")["candidates"]
    ] == pytest.approx([1, 1])
    actors = draw(
        dict(
            REQUEST,
            request_id="actors",
            eligibility={"mode": "public", "tags": {"kind": "actor"}},
        ),
        {"actor"},
    )
    assert actors != movies
    assert draw(dict(body, request_id="again"), {"a", "b"}) == movies
    client.post(
        "/v1/events",
        json={
            "actor": REQUEST["actor"],
            "surface": "home",
            "policy_revision": 1,
            "events": [
                {
                    "event_id": "hide-b",
                    "action": "hide",
                    "value": True,
                    "document_id": "b",
                    "state_revision": 1,
                    "occurred_at": datetime.fromtimestamp(NOW, UTC).isoformat(),
                }
            ],
        },
    ).raise_for_status()
    visible = dict(body, request_id="visible")
    assert draw(visible, {"a"}) != movies
    assert client.post("/v1/recommend", json=visible).status_code == 200
    publish(client, "a", DENSE, rev=2, kind="genre", region="us").raise_for_status()
    replay = client.post("/v1/recommend", json=visible)
    assert replay.status_code == 409 and replay.json()["code"] == "decision_superseded"
    empty = client.post("/v1/recommend", json=dict(body, request_id="fresh")).json()
    assert empty["items"] == []
    count = db.execute("SELECT COUNT(*) FROM feed_inventories").fetchone()[0]
    report = maintenance.prune(path, now=NOW + 2 * 86400, retention_seconds=86400)
    assert report["inventories_deleted"] == count


def test_tags_require_public_mode_and_nonempty_distinct_strings(api):
    client, _, _ = api
    setup_policy(client)
    for tags in [{}, {"": "a"}, {"a": []}, {"a": ["x", "x"]}, {"a": [""]}, {"a": 1}]:
        req = dict(REQUEST, eligibility={"mode": "public", "tags": tags})
        assert client.post("/v1/recommend", json=req).status_code == 400
    scope = {"mode": "allowlist", "document_ids": ["a"], "tags": {"kind": "movie"}}
    assert (
        client.post("/v1/recommend", json=dict(REQUEST, eligibility=scope)).status_code
        == 400
    )
