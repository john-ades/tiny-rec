"""Run with uv run --locked python examples/graph_recommendations.py."""

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from tiny_rec import create_app

SPACE = "relations-v1"


def demo(client):
    def publish(key, kind, edges=(), **metadata):
        part = {
            "name": "links",
            "space_id": SPACE,
            "type": "graph",
            "edges": list(edges),
        }
        client.put(
            "/v1/documents/" + key,
            json={
                "revision": 1,
                "visibility": "public",
                "metadata": {"kind": kind, **metadata},
                "parts": [part],
            },
        ).raise_for_status()

    def connect(*edges):
        response = client.post(
            "/v1/edges", json={"space_id": SPACE, "edges": list(edges)}
        )
        return response.raise_for_status().json()

    def recommend(request_id, seeds, tags, limit=1):
        response = client.post(
            "/v1/recommend",
            json={
                "actor": {"kind": "guest", "id": "newcomer"},
                "surface": "discover",
                "request_id": request_id,
                "seed_document_ids": seeds,
                "eligibility": {"mode": "public", "tags": tags},
                "limit": limit,
            },
        )
        items = response.raise_for_status().json()["items"]
        for item in items:
            print(request_id, item["document_id"], "via", item.get("via_document_id"))
        return items

    client.put(
        "/v1/surfaces/discover/policy",
        json={
            "revision": 1,
            "actions": {},
            "feed": {"space_weights": {SPACE: 1}, "exploration": 0, "diverse": False},
        },
    ).raise_for_status()

    # Ten selections share a tag with a movie that also has a new tag.
    # The common tags remain unpublished, so only the new tags can be shown.
    favorites = [f"movie:{i}" for i in range(10)]
    for i, key in enumerate(favorites):
        tag = "tag:heist" if i < 5 else "tag:mystery"
        publish(key, "movie", [{"relation": "tag", "target_id": tag}], genre="crime")
    publish(
        "movie:night-shift",
        "movie",
        [
            {
                "relation": "tag",
                "targets": ["tag:heist", "tag:mystery", "tag:locked-room"],
            }
        ],
        genre="crime",
    )
    publish("tag:locked-room", "tag")
    publish("tag:sailing", "tag")
    (discovery,) = recommend("three-hops", favorites, {"kind": "tag"})
    assert discovery["document_id"] == "tag:locked-room"
    assert discovery["via_document_id"] == "tag:heist"

    # Add cast data separately. The actor bridges two genres without a document.
    publish("movie:encore", "movie", genre="musical")
    publish("movie:other", "movie", genre="drama")
    result = connect(
        {
            "source_id": "actor:lee",
            "relation": "appears_in",
            "targets": [favorites[0], "movie:encore"],
            "revision": 1,
        }
    )
    assert result["applied"] == 2
    (movie,) = recommend(
        "two-hops", [favorites[0]], {"kind": "movie", "genre": ["drama", "musical"]}
    )
    assert movie["document_id"] == "movie:encore"
    assert movie["via_document_id"] == "actor:lee"

    # Alice endorses Carol. A bot pointing at Alice gets no reverse path.
    def directed(source, relation, target):
        return {
            "source_id": source,
            "relation": relation,
            "target_id": target,
            "revision": 1,
            "reverse_weight": 0,
        }

    for author in ("alice", "carol", "bot"):
        publish("post:" + author, "post")
    connect(
        directed("creator:alice", "wrote", "post:alice"),
        directed("creator:alice", "endorses", "creator:carol"),
        directed("creator:carol", "wrote", "post:carol"),
        directed("creator:bot", "endorses", "creator:alice"),
        directed("creator:bot", "wrote", "post:bot"),
    )
    posts = recommend("social", ["creator:alice"], {"kind": "post"}, limit=2)
    assert [p["document_id"] for p in posts] == ["post:alice", "post:carol"]
    assert posts[1]["via_document_id"] == "creator:carol"


if __name__ == "__main__":
    # Exercise the HTTP contract locally with a fresh, disposable catalog.
    credentials = {
        "local": {"app": "demo", "scopes": ["policy", "catalog", "recommend"]}
    }
    with TemporaryDirectory() as folder:
        app = create_app(Path(folder) / "graph.sqlite", credentials)
        with TestClient(app, headers={"Authorization": "Bearer local"}) as client:
            demo(client)
