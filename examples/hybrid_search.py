"""Run from a checkout with uv run --locked python -m examples.hybrid_search."""

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from tiny_rec.api import create_app


def search(documents, queries, **feed):
    """Use a fresh in-process service so no running catalog is touched."""
    credentials = {
        "demo": {"app": "demo", "scopes": ["policy", "catalog", "recommend"]}
    }
    headers = {"Authorization": "Bearer demo"}
    with (
        TemporaryDirectory() as folder,
        TestClient(
            create_app(Path(folder) / "demo.sqlite", credentials), headers=headers
        ) as client,
    ):
        client.put(
            "/v1/surfaces/search/policy",
            json={"revision": 1, "actions": {}, "feed": feed},
        ).raise_for_status()
        for doc, parts in documents.items():
            client.put(
                "/v1/documents/" + doc,
                json={"revision": 1, "visibility": "public", "parts": parts},
            ).raise_for_status()
        result = (
            client.post(
                "/v1/recommend",
                json={
                    "actor": {"kind": "guest", "id": "reader"},
                    "request_id": "first",
                    "surface": "search",
                    "limit": 3,
                    "eligibility": {"mode": "public"},
                    "seed_vectors": queries,
                },
            )
            .raise_for_status()
            .json()
        )
    print([item["document_id"] for item in result["items"]])


def parts(subject, term, tokens):
    return [
        {
            "name": "subject",
            "type": "dense",
            "space_id": "topics-v1",
            "vector": subject,
        },
        {
            "name": "terms",
            "type": "sparse",
            "space_id": "words-v1",
            "indices": [term],
            "values": [1.5],
        },
        {
            "name": "passage",
            "type": "multivector",
            "space_id": "passages-v1",
            "vectors": tokens,
        },
    ]


if __name__ == "__main__":
    search(
        {
            "balcony": parts([1, 0, 0], 42, [[1, 0], [0, 1]]),
            "garden": parts([0.9, 0.1, 0], 71, [[1, 0]]),
            "piano": parts([0, 0, 1], 19, [[-1, 0]]),
        },
        parts([1, 0, 0], 42, [[1, 0], [0, 1]]),
        retrieval_mode="cascade",
        space_weights={"topics-v1": 2, "words-v1": 1, "passages-v1": 1},
    )
