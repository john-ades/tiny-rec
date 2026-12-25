"""Use a real host encoder and inspect shadow scores on a disposable surface."""

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from tiny_rec import store
from tiny_rec.api import create_app

from .granite_embeddings import GraniteEncoder


def main():
    titles = {
        "aperture": "How to balance shutter speed and aperture for portraits",
        "lens": "Choosing a portrait lens for a digital camera",
        "compost": "Making garden compost for a vegetable bed",
    }
    query = "Setting camera aperture for a portrait"
    encoder = GraniteEncoder()
    texts = [query, *titles.values()]
    vocabulary = {
        word: i for i, word in enumerate(sorted(set(" ".join(texts).lower().split())))
    }

    def parts(text, row):
        terms = sorted({vocabulary[w] for w in text.lower().split()})
        return [
            {"name": "title", "space_id": encoder.space_id, "vector": row.tolist()},
            {
                "name": "words",
                "type": "sparse",
                "space_id": "demo-words-v1",
                "indices": terms,
                "values": [1] * len(terms),
            },
        ]

    seed, *documents = [
        parts(text, row) for text, row in zip(texts, encoder.encode(texts), strict=True)
    ]
    credentials = {
        "demo": {"app": "demo", "scopes": ["catalog", "policy", "recommend", "events"]}
    }
    with TemporaryDirectory() as root:
        path = Path(root) / "demo.sqlite"
        with TestClient(
            create_app(path, credentials), headers={"Authorization": "Bearer demo"}
        ) as client:
            client.put(
                "/v1/surfaces/articles/policy",
                json={
                    "revision": 1,
                    "actions": {"save": {"kind": "state", "key": "saved", "weight": 1}},
                    "objective": {"action": "save", "window_seconds": 86400},
                },
            ).raise_for_status()
            for doc, blocks in zip(titles, documents, strict=True):
                client.put(
                    "/v1/documents/" + doc,
                    json={"revision": 1, "visibility": "public", "parts": blocks},
                ).raise_for_status()
            response = (
                client.post(
                    "/v1/recommend",
                    json={
                        "actor": {"kind": "guest", "id": "reader"},
                        "surface": "articles",
                        "eligibility": {"mode": "public"},
                        "request_id": "first",
                        "seed_vectors": seed,
                        "limit": 3,
                    },
                )
                .raise_for_status()
                .json()
            )
            print(query)
            for item in response["items"]:
                print("  ", titles[item["document_id"]])
        # Operator inspection only. Never send these diagnostics to a reader.
        with closing(store.connect(path)) as db:
            audit = json.loads(
                db.execute(
                    "SELECT audit FROM decisions WHERE request_id='first'"
                ).fetchone()[0]
            )
        print("Ranked with", audit["feed"]["strategy"])
        print(
            "Shadow spaces",
            sorted(
                {s for c in audit["candidates"] for s in c.get("shadow_signals", {})}
            ),
        )


if __name__ == "__main__":
    main()
