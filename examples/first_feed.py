"""Publish a small catalog and request a personalized feed from a running Tiny Rec server."""

import json
import os
from datetime import UTC, datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4


def event(action, document_id, **fields):
    return {
        "event_id": uuid4().hex,
        "action": action,
        "document_id": document_id,
        "occurred_at": datetime.now(UTC).isoformat(),
        **fields,
    }


def main():
    token = os.environ.get("TINY_REC_TOKEN")
    if not token:
        raise SystemExit(
            "Set TINY_REC_TOKEN to a bearer token configured on the server."
        )
    base_url = os.environ.get("TINY_REC_URL", "http://127.0.0.1:8000").rstrip("/")

    def call(method, path, body):
        request = Request(
            base_url + "/v1" + path,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            method=method,
        )
        try:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except HTTPError as exc:
            raise SystemExit(
                f"{method} {path} returned {exc.code}: {exc.read().decode()}"
            ) from exc
        except URLError as exc:
            raise SystemExit(f"Could not reach {base_url}: {exc.reason}") from exc

    actor = {"kind": "user", "id": uuid4().hex}
    surface = "home"

    def send(revision, events):
        batch = {
            "actor": actor,
            "surface": surface,
            "policy_revision": revision,
            "events": events,
        }
        result = call("POST", "/events", batch)
        for row in result["results"]:
            if row["status"] not in {"accepted", "duplicate"}:
                raise SystemExit(f"Event delivery needs attention: {row}")
        return result

    policy = call(
        "PUT",
        f"/surfaces/{surface}/policy",
        {
            "revision": 1,
            "actions": {
                "chosen": {"kind": "state", "key": "interest", "weight": 1},
                "opened": {
                    "kind": "observation",
                    "reducer": "presence",
                    "weight": 0.05,
                },
                "bookmark": {"kind": "state", "key": "saved", "weight": 0.8},
            },
            "objective": {"action": "bookmark", "window_seconds": 86400},
        },
    )
    titles = {
        "garden": "Growing vegetables",
        "tomatoes": "Caring for tomato seedlings",
        "jazz": "A guide to jazz improvisation",
    }
    for document_id, title in titles.items():
        call(
            "PUT",
            f"/documents/{document_id}",
            {
                "revision": 1,
                "visibility": "public",
                "parts": [{"name": "title", "text": title}],
            },
        )

    # This reader picked gardening at signup. Only the two articles belong in the feed.
    signup = send(
        policy["revision"], [event("chosen", "garden", value=True, state_revision=1)]
    )
    request_id = uuid4().hex
    feed = call(
        "POST",
        "/recommend",
        {
            "actor": actor,
            "surface": surface,
            "request_id": request_id,
            "limit": 2,
            "eligibility": {"mode": "allowlist", "document_ids": ["tomatoes", "jazz"]},
            "min_profile_revision": signup["profile_revision"],
        },
    )
    print("Request ID:", request_id)
    print("Ranked feed:", ", ".join(item["document_id"] for item in feed["items"]))
    if not feed["items"]:
        raise SystemExit("The example expected an eligible article.")

    # The demo displays the first card and simulates the reader opening it.
    item = feed["items"][0]
    document_id = item["document_id"]
    print("Displayed:", titles[document_id])
    impression = item["impression_token"]
    feedback = send(
        feed["policy_revision"],
        [
            event("$visible", document_id, impression_token=impression),
            event(
                "opened", document_id, impression_token=impression, visit_id=uuid4().hex
            ),
        ],
    )
    print("Feedback:", ", ".join(row["status"] for row in feedback["results"]))


if __name__ == "__main__":
    main()
