"""Trusted host calls into the same engine as /v1, inside a local transaction."""

import json
import time
from datetime import UTC, datetime

from fastapi import HTTPException

from tiny_rec import engine, store

from .data import Dataset

SURFACE = "discover"
REVISION = 2
WINDOW = 300


def actor(uid):
    return {"kind": "user", "id": uid}


def active_revision(db, app):
    return engine.get_policy(db, app, SURFACE)["revision"]


def deliver(db, app, uid, event, revision=REVISION):
    batch = {
        "actor": actor(uid),
        "surface": SURFACE,
        "policy_revision": revision,
        "events": [event],
    }
    result = engine.ingest(db, app, batch, ["events"], time.time())["results"][0]
    if result["status"] not in ("accepted", "duplicate"):
        raise HTTPException(409, result["code"])


def publish(core, db, app, dataset: Dataset):
    actions = {
        "open": {"kind": "observation", "reducer": "presence", "weight": 0.28},
        "read": {"kind": "observation", "reducer": "presence", "weight": 0.22},
        "clear": {"kind": "state", "key": "rating", "weight": 0},
    }
    # State objectives follow their key across actions, including v1 ratings.
    # This alias defines the utility of a win. No second rating event is sent.
    actions["positive"] = {"kind": "state", "key": "rating", "weight": 1}
    for value, weight in dataset.weights.items():
        actions[f"rate-{value:g}"] = {
            "kind": "state",
            "key": "rating",
            "weight": weight,
        }
    # A shared surface lets an open from search influence home and vice versa.
    # No recent-display deduction, so the decision prior is pure taste affinity.
    spaces = {"content-v1": 4, "audience-v1": 1}
    policy = {
        "revision": REVISION,
        "actions": actions,
        "objective": {
            "action": "positive",
            "window_seconds": WINDOW,
            "positive_weight_only": True,
        },
        "feed": {
            "prefer_unseen": False,
            "space_weights": spaces,
            "interest_similarity": 0.38,
            "exploration": 0.15,
        },
    }
    if dataset.graph_edges:
        # Revision 2 is the simulation default. A pre-graph installation may
        # already have published the old v2 policy. Preserve that immutable
        # scope for late events and publish the graph policy once at v3.
        if db.execute(
            "SELECT 1 FROM policies WHERE app=? AND surface=? AND revision=? AND body=?",
            (app, SURFACE, REVISION, store.packed(policy)),
        ).fetchone():
            policy["revision"] = REVISION + 1
        spaces["relations-v1"] = 2
    engine.write_policy(db, app, SURFACE, policy)
    revision = dataset.document_revision + (2 if dataset.graph_edges else 1)
    for doc, item in dataset.items.items():
        body = {
            "revision": revision,
            "visibility": "public",
            "parts": dataset.parts(item["features"]),
        }
        if dataset.graph_edges:
            body["parts"].append(
                {
                    "name": "relations",
                    "type": "graph",
                    "space_id": "relations-v1",
                    "edges": dataset.doc_edges[doc],
                }
            )
        if item.get("group"):
            body["metadata"] = {"cluster": item["group"]}
        core.document(db, app, doc, revision, body)

    # Import once in the same transaction. No invented displays, dates or tokens.
    if not db.execute("SELECT 1 FROM imports WHERE app=?", (app,)).fetchone():
        imported = datetime.now(UTC).isoformat()
        for user, doc, rating in dataset.ratings:
            deliver(
                db,
                app,
                "seed/" + user,
                {
                    "event_id": f"seed/{user}/{doc}",
                    "document_id": doc,
                    "occurred_at": imported,
                    "action": f"rate-{rating}",
                    "value": True,
                    "state_revision": 1,
                },
                revision=policy["revision"],
            )
        db.execute("INSERT INTO imports VALUES (?)", (app,))


def card(dataset, doc):
    item = dataset.items[doc]
    return {
        "id": doc,
        **{
            k: v
            for k, v in item.items()
            if k not in ("features", "search", "details", "group", "related_ids")
        },
    }


def explanations(audit, dataset: Dataset) -> dict[str, str]:
    loaded = audit if isinstance(audit, dict) else store.loads(audit)
    result = {}
    for candidate in loaded["candidates"]:
        doc = candidate["document_id"]
        label = dataset.bridge_labels.get(candidate.get("via_document_id"))
        if (
            label
            and candidate["prior"] > 0
            and label != dataset.items.get(doc, {}).get("name")
        ):
            result[doc] = label
    return result


def match_fields(audit, dataset):
    # Only return the rounded prior and its display label to the browser.
    loaded = store.loads(audit)
    via = explanations(loaded, dataset)
    result = {}
    for candidate in loaded["candidates"]:
        doc = candidate["document_id"]
        score = round(candidate["prior"] * 100)
        result[doc] = {"score": score}
        if score > 0 and doc in via:
            result[doc]["via"] = via[doc]
    return result


def recommend(core, db, app, dataset, account, query, request_id):
    matches = dataset.matches(query)
    if not query:
        # Discovery should never resurface an explicit dislike, even in an
        # exploration slot. Its public vector still supplies negative evidence.
        disliked = {
            row[0]
            for row in db.execute(
                """SELECT document_id FROM states WHERE app=? AND actor=? AND key='rating'
               AND value=1 AND weight<0""",
                (app, "user:" + account["id"]),
            )
        }
        matches = [doc for doc in matches if doc not in disliked]
    if not matches:
        return {"items": []}
    # Keep the original small catalogs fully browsable. Bound the number of
    # issued impressions and rendered cards for larger hosts.
    limit = 12
    if query:
        limit = len(matches) if len(dataset.items) <= 144 else 48
    body = {
        "request_id": request_id,
        "actor": actor(account["id"]),
        "surface": SURFACE,
        "eligibility": {"mode": "allowlist", "document_ids": matches},
        "limit": min(limit, len(matches)),
        "seed_vectors": [
            dataset.vector({choice: 1}) for choice in json.loads(account["choices"])
        ],
    }
    result = core.recommend(db, app, body, time.time())
    row = db.execute(
        "SELECT audit FROM decisions WHERE app=? AND request_id=?", (app, request_id)
    ).fetchone()
    affinity = match_fields(row["audit"], dataset)
    items = []
    for impression in result["items"]:
        doc = impression["document_id"]
        items.append(
            {
                **card(dataset, doc),
                "token": impression["impression_token"],
                **affinity[doc],
            }
        )
    return {"items": items, "total": len(matches)}


def current_rating(db, app, uid, doc, dataset):
    row = db.execute(
        "SELECT revision, value, weight FROM states WHERE app=? AND actor=? AND document_id=? AND key='rating'",
        (app, "user:" + uid, doc),
    ).fetchone()
    value = None
    if row and row["value"]:
        value = next(
            k for k, weight in dataset.weights.items() if weight == row["weight"]
        )
    return {"revision": row["revision"] if row else 0, "value": value}


def item_page(db, app, dataset, uid, token):
    row = db.execute(
        """SELECT i.document_id, d.audit FROM impressions i JOIN decisions d USING(app, request_id)
        WHERE i.app=? AND i.actor=? AND i.token=?""",
        (app, "user:" + uid, token),
    ).fetchone()
    if not row:
        raise HTTPException(404, "This result isn’t in your account.")
    doc = row["document_id"]
    return {
        **card(dataset, doc),
        "token": token,
        **match_fields(row["audit"], dataset)[doc],
        "details": dataset.items[doc]["details"],
        **current_rating(db, app, uid, doc, dataset),
    }


def record(db, app, uid, dataset, event):
    action = event.action
    doc = event.id
    if doc not in dataset.items:
        raise HTTPException(404, "Unknown item.")
    impression = db.execute(
        """SELECT policy_revision FROM impressions WHERE app=? AND actor=?
           AND document_id=? AND surface=? AND token=?""",
        (app, "user:" + uid, doc, SURFACE, event.token),
    ).fetchone()
    if not impression:
        raise HTTPException(409, "invalid_attribution")
    revision = impression["policy_revision"]
    data = {"document_id": doc, "impression_token": event.token, "action": action}
    event_id = f"{event.token}/{action}"
    if action == "rate":
        if (
            "value" not in event.model_fields_set
            or event.revision is None
            or (event.value is not None and event.value not in dataset.weights)
        ):
            raise HTTPException(400, "Invalid rating or revision.")
        event_id += f"/{event.revision}"
        data.update(
            action="clear" if event.value is None else f"rate-{event.value:g}",
            value=event.value is not None,
            state_revision=event.revision,
        )
        if event.from_history:
            # The saved result identifies the item, but editing a rating from
            # Activity is organic. Do not credit the old recommendation again.
            if not db.execute(
                """SELECT 1 FROM events WHERE app=? AND actor=? AND document_id=?
                   AND token=? AND json_extract(body,'$.action')='open'""",
                (app, "user:" + uid, doc, event.token),
            ).fetchone():
                raise HTTPException(404, "Unknown activity.")
            del data["impression_token"]
            event_id = f"activity/{uid}/{doc}/{event.revision}"
    # Reuse the immutable timestamp on retries. Engine checks payload identity,
    # token ownership, document binding and monotonic state revisions.
    old = db.execute(
        "SELECT body,policy_revision FROM events WHERE app=? AND event_id=?",
        (app, event_id),
    ).fetchone()
    data["event_id"] = event_id
    data["occurred_at"] = (
        json.loads(old["body"])["occurred_at"] if old else datetime.now(UTC).isoformat()
    )
    # Keep retries and late feedback on the original policy. Activity is
    # organic and has no impression to pin its policy to.
    if event.from_history and action == "rate":
        revision = old["policy_revision"] if old else active_revision(db, app)
    deliver(db, app, uid, data, revision)
    return current_rating(db, app, uid, doc, dataset)


def history(db, app, uid, dataset):
    rows = db.execute(
        """SELECT document_id, token, occurred FROM events
           WHERE app=? AND actor=? AND effective=1 AND json_extract(body,'$.action')='open'
           ORDER BY occurred DESC""",
        (app, "user:" + uid),
    )
    items = {}
    for row in rows:
        doc = row["document_id"]
        if doc not in items:
            items[doc] = {
                **card(dataset, doc),
                "token": row["token"],
                "opened": row["occurred"],
                **current_rating(db, app, uid, doc, dataset),
            }
    return {"items": list(items.values())}
