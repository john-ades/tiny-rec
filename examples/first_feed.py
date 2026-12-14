"""A reader starts with gardening, then saves a recommendation on another topic."""

import asyncio
import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx

ARTICLES = {
    "balcony": ("garden", "Growing tomatoes on a balcony"),
    "soil": ("garden", "Making compost for vegetable beds"),
    "piano": ("jazz", "Your first jazz piano chords"),
    "swing": ("jazz", "Finding the swing rhythm in a jazz trio"),
    "lens": ("photo", "Choosing a lens for portrait photography"),
    "sky": ("photo", "Photographing the night sky"),
}


async def demo(client: httpx.AsyncClient):
    async def call(method, path, **body):
        response = await client.request(method, "/v1" + path, json=body)
        return response.raise_for_status().json()

    reader = {"actor": {"kind": "user", "id": uuid4().hex}, "surface": "first-feed"}
    await call(
        "PUT",
        "/surfaces/first-feed/policy",
        revision=1,
        actions={"save": {"kind": "state", "key": "saved", "weight": 1}},
        objective={"action": "save", "window_seconds": 86400},
    )
    for doc, (topic, _title) in {
        **ARTICLES,
        "signup": ("garden", "Vegetable gardening"),
    }.items():
        await call(
            "PUT",
            "/documents/" + doc,
            revision=1,
            visibility="public",
            metadata={"cluster": topic},
            parts=[
                {
                    "name": "topic",
                    "space_id": "demo-topics-v1",
                    "vector": [int(topic == t) for t in ("garden", "jazz", "photo")],
                }
            ],
        )

    async def recommend(limit, **options):
        request_id = uuid4().hex
        result = await call(
            "POST",
            "/recommend",
            **reader,
            request_id=request_id,
            eligibility={"mode": "allowlist", "document_ids": list(ARTICLES)},
            limit=limit,
            **options,
        )
        if os.getenv("TINY_REC_TOKEN"):
            print("Request ID", request_id)
        return result

    def event(card, action, **fields):
        return dict(
            event_id=uuid4().hex,
            action=action,
            document_id=card["document_id"],
            impression_token=card["impression_token"],
            occurred_at=datetime.now(UTC).isoformat(),
            **fields,
        )

    initial = await recommend(2, seed_document_ids=["signup"])
    first, other = initial["items"]
    print("Signed up for gardening")
    for card in (first, other):
        print("  ", ARTICLES[card["document_id"]][1])

    saved = ARTICLES[other["document_id"]]
    print("Saved  ", saved[1])
    feedback = await call(
        "POST",
        "/events",
        **reader,
        policy_revision=initial["policy_revision"],
        events=[
            event(first, "$visible"),
            event(other, "$visible"),
            event(other, "save", value=True, state_revision=1),
        ],
    )
    if any(row["status"] != "accepted" for row in feedback["results"]):
        raise SystemExit(feedback["results"])
    updated = await recommend(1, min_profile_revision=feedback["profile_revision"])
    next_id = updated["items"][0]["document_id"]
    print("Next   ", ARTICLES[next_id][1])
    return first["document_id"], other["document_id"], next_id


async def main():
    token = os.getenv("TINY_REC_TOKEN")
    transport = None
    with TemporaryDirectory() as folder:
        if not token:
            from tiny_rec.api import create_app

            token = "local"
            credentials = {
                token: {
                    "app": "demo",
                    "scopes": ["catalog", "policy", "recommend", "events"],
                }
            }
            app = create_app(Path(folder) / "demo.sqlite", credentials)
            transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            base_url=os.getenv("TINY_REC_URL", "http://127.0.0.1:8000"),
            transport=transport,
            headers={"Authorization": "Bearer " + token},
            timeout=60,
        ) as client:
            await demo(client)


if __name__ == "__main__":
    asyncio.run(main())
