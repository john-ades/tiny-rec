"""Synthetic app policies, catalogs, hosts and user behavior for the seeded replay."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from fastapi.testclient import TestClient

from ..api import create_app

DAY = 86_400
START = 1_735_689_600.0  # 2025-01-01 UTC in the experiment
DAYS = 48
ACTORS_PER_DAY = 9
VISITS_PER_ACTOR = 4
LOOP_USERS = 80
LOOP_STEPS = 6
DOCS_PER_TOPIC = 16
FIRST_FEED_DRAWS = 20
CREDENTIALS = {
    f"fixture-{app}": {
        "app": app,
        "scopes": ["catalog", "policy", "recommend", "events", "outcomes"],
    }
    for app in ("reader", "docs")
}


@dataclass(frozen=True)
class Topic:
    name: str
    details: tuple[str, str, str, str]


@dataclass(frozen=True)
class Domain:
    app: str
    surface: str
    target: str
    detail: str
    topics: tuple[Topic, ...]


READER = Domain(
    "reader",
    "read-next",
    "bookmark",
    "inspect_sources",
    (
        Topic(
            "Gardening",
            (
                "tomato seedlings",
                "raised garden beds",
                "compost for vegetables",
                "pruning fruit trees",
            ),
        ),
        Topic(
            "Local news",
            (
                "city council elections",
                "neighborhood reporting",
                "public transit funding",
                "town budget hearings",
            ),
        ),
        Topic(
            "Astronomy",
            (
                "distant galaxies",
                "orbital telescopes",
                "pulsar observations",
                "planetary orbits",
            ),
        ),
        Topic(
            "Music",
            (
                "orchestral rehearsals",
                "jazz improvisation",
                "concert acoustics",
                "piano recitals",
            ),
        ),
        Topic(
            "Cooking",
            (
                "sourdough starters",
                "boiling pasta",
                "fermented pickles",
                "roasting vegetables",
            ),
        ),
        Topic(
            "Mountaineering",
            (
                "glacier crossings",
                "alpine ridges",
                "ice climbing",
                "summit expeditions",
            ),
        ),
    ),
)
DOCS = Domain(
    "docs",
    "help-home",
    "example_import",
    "preview_example",
    (
        Topic(
            "Database backups",
            (
                "restore snapshots",
                "transaction log backups",
                "point-in-time recovery",
                "replication lag",
            ),
        ),
        Topic(
            "Network routing",
            (
                "packet forwarding",
                "subnet masks",
                "routing tables",
                "traceroute diagnostics",
            ),
        ),
        Topic(
            "Typography",
            (
                "font substitution",
                "kerning controls",
                "ligature settings",
                "baseline grids",
            ),
        ),
        Topic(
            "Geospatial mapping",
            (
                "coordinate projections",
                "map tiles",
                "contour layers",
                "geocoding addresses",
            ),
        ),
        Topic(
            "Audio editing",
            (
                "waveform trimming",
                "noise reduction",
                "track equalization",
                "sample rate conversion",
            ),
        ),
        Topic(
            "Spreadsheets",
            ("pivot tables", "cell references", "worksheet formulas", "range sorting"),
        ),
    ),
)
DOMAINS = (READER, DOCS)


def stream(seed: int, *names) -> np.random.Generator:
    label = json.dumps([seed, *names], separators=(",", ":")).encode()
    return np.random.default_rng(
        int.from_bytes(hashlib.sha256(label).digest()[:16], "big")
    )


def date(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).isoformat()


def doc_id(topic: int, number: int) -> str:
    return f"t{topic}-d{number:02d}"


def topic_of(doc: str) -> int:
    return int(doc.split("-", 1)[0][1:])


def policy(domain: Domain):
    outcome = (
        {"kind": "state", "key": "saved", "weight": 0.85}
        if domain.app == "reader"
        else {"kind": "outcome", "weight": 0.85}
    )
    return {
        "revision": 1,
        "actions": {
            "signup_interest": {"kind": "state", "key": "onboarding", "weight": 1.0},
            "open": {"kind": "observation", "reducer": "presence", "weight": 0.03},
            "progress": {
                "kind": "observation",
                "reducer": "maximum",
                "saturates_at": 1,
                "weight": 0.30,
            },
            "active_seconds": {
                "kind": "observation",
                "reducer": "maximum",
                "saturates_at": 10,
                "weight": 0.18,
            },
            domain.detail: {
                "kind": "observation",
                "reducer": "presence",
                "weight": 0.04,
            },
            domain.target: outcome,
        },
        "objective": {"action": domain.target, "window_seconds": DAY},
        "context_matches": {"daypart": {"document_field": "edition", "boost": 0.02}},
    }


@dataclass
class SimClock:
    now: float = START

    def __call__(self):
        return self.now


class Host:
    """The simulated application uses the same authenticated API as a real host."""

    def __init__(self, client, clock, domain, surface=None):
        self.client, self.clock, self.domain = client, clock, domain
        self.surface = surface or domain.surface
        self.headers = {"Authorization": f"Bearer fixture-{domain.app}"}
        self.eligible = [
            doc_id(t, i)
            for t in range(len(domain.topics))
            for i in range(1, DOCS_PER_TOPIC + 1)
        ]

    def call(self, method, path, body):
        response = self.client.request(method, path, json=body, headers=self.headers)
        if response.status_code != 200:
            raise RuntimeError(
                f"{method} {path} returned {response.status_code}: {response.text[:700]}"
            )
        return response.json()

    def install(self, catalog=True):
        self.call("PUT", f"/v1/surfaces/{self.surface}/policy", policy(self.domain))
        if not catalog:
            return
        for t, topic in enumerate(self.domain.topics):
            for i in range(DOCS_PER_TOPIC + 1):
                detail = topic.details[i % len(topic.details)]
                form = (
                    "Field notes",
                    "Practical examples",
                    "Common questions",
                    "A closer look",
                )[(i // 4) % 4]
                title = (
                    f"{topic.name} introduction"
                    if i == 0
                    else f"{topic.name}: {detail} — {form}"
                )
                section = f"Explore {detail} in {topic.name.lower()}. " + ". ".join(
                    topic.details
                )
                self.call(
                    "PUT",
                    f"/v1/documents/{doc_id(t, i)}",
                    {
                        "revision": 1,
                        "visibility": "public",
                        "parts": [
                            {"name": "title", "text": title},
                            {"name": "section", "text": section},
                        ],
                        "metadata": {"edition": ("morning", "evening")[i % 2]},
                    },
                )

    def send(self, actor, events, *, allow_duplicate=False):
        if not events:
            return None
        response = self.call(
            "POST",
            "/v1/events",
            {
                "actor": {"kind": "user", "id": actor},
                "surface": self.surface,
                "policy_revision": 1,
                "events": events,
            },
        )
        for result in response["results"]:
            if result["status"] == "accepted" or (
                allow_duplicate and result["status"] == "duplicate"
            ):
                continue
            raise RuntimeError(f"Unexpected event acknowledgement: {result}")
        return response

    def feed(self, actor, request, *, limit=5):
        return self.call(
            "POST",
            "/v1/recommend",
            {
                "actor": {"kind": "user", "id": actor},
                "request_id": request,
                "surface": self.surface,
                "limit": limit,
                "context": {"daypart": "morning"},
                "eligibility": {"mode": "allowlist", "document_ids": self.eligible},
            },
        )

    def onboard(self, actor, topics):
        self.send(
            actor,
            [
                {
                    "event_id": f"signup:{actor}:{topic}",
                    "document_id": doc_id(topic, 0),
                    "occurred_at": date(self.clock.now),
                    "action": "signup_interest",
                    "value": True,
                    "state_revision": 1,
                }
                for topic in topics
            ],
        )


@contextmanager
def service(path, clock, encoder):
    with TestClient(
        create_app(path, CREDENTIALS, clock=clock, encoder=encoder)
    ) as client:
        yield client


def event(visit, doc, action, t, *, suffix=None, token=None, **fields):
    data = {
        "event_id": f"{visit}:{suffix or action}",
        "action": action,
        "occurred_at": date(t),
        "document_id": doc,
        "visit_id": visit,
        **fields,
    }
    if token:
        data["impression_token"] = token
    return data


@dataclass(frozen=True)
class Behavior:
    progress: float
    seconds: float
    detail: bool
    hidden_probability: float


def behavior(domain, interested, rng):
    # Interest causes two independent effects: early telemetry and a later outcome.
    # The fitted scorer never sees 'interested', this probability, or the simulator topic.
    detail = bool(rng.random() < (0.91 if interested else 0.08))
    seconds = rng.uniform(1.0, 9.0)
    if domain.app == "docs":
        progress = rng.beta(2, 4) if interested else rng.beta(4, 2)
    else:
        progress = rng.beta(3, 2) if interested else rng.beta(2, 3)
    return Behavior(
        float(progress), float(seconds), detail, 0.82 if interested else 0.065
    )


def observations(domain, visit, doc, at, b, token=None):
    rows = [
        event(visit, doc, "open", at, token=token),
        event(visit, doc, "progress", at + 4, token=token, value=b.progress),
        event(visit, doc, "active_seconds", at + 9, token=token, value=b.seconds),
    ]
    if b.detail:
        rows.append(event(visit, doc, domain.detail, at + 7, token=token))
    return rows


def outcome(domain, visit, doc, at, token=None, revision=1, retract=False):
    if domain.app == "reader":
        fields = {"value": not retract, "state_revision": revision}
    else:
        fields = {
            "status": "retracted" if retract else "confirmed",
            "occurrence_id": f"import:{visit}",
            "occurrence_revision": revision,
        }
    return event(
        visit,
        doc,
        domain.target,
        at,
        suffix=f"target-{revision}",
        token=token,
        **fields,
    )
