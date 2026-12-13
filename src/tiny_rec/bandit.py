"""Scope-qualified VW model lifecycle and closed-window feedback attribution."""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import defaultdict

from . import learning, ranking
from .store import packed


def _active(conn, scope):
    row = conn.execute(
        "SELECT version FROM vw_active WHERE app=? AND surface=? AND policy_revision=?",
        scope,
    ).fetchone()
    return row[0] if row else 0


def _same_target(action, mapping, target, spec):
    if not mapping or mapping["kind"] != spec["kind"]:
        return False
    if spec["kind"] == "state":
        return mapping["key"] == spec["key"]
    return action == target


def _rewards(conn, scope, as_of):
    app, surface, revision = scope
    policies = {
        (s, r): json.loads(body)
        for s, r, body in conn.execute(
            "SELECT surface,revision,body FROM policies WHERE app=?", (app,)
        )
    }
    if (surface, revision) not in policies:
        raise ValueError("Unknown surface policy revision")
    policy = policies[surface, revision]
    objective = policy.get("objective")
    counts = {
        "decisions": 0,
        "unseen": 0,
        "immature": 0,
        "coverage_unknown": 0,
        "already_held": 0,
        "observed": 0,
        "positive_labels": 0,
    }
    if not objective:
        counts["missing_objective"] = True
        return [], counts

    target = objective["action"]
    spec = policy["actions"][target]
    # Fetch accepted decision-linked and organic corrections. State keys and
    # occurrence identities live across surfaces and policy revisions in the app.
    events = conn.execute(
        """SELECT actor,document_id,surface,policy_revision,event_id,occurred,received,body
           FROM events WHERE app=? AND effective=1 AND received<=? AND occurred<=?
           ORDER BY occurred,received,event_id""",
        (app, as_of, as_of),
    )
    by_document = defaultdict(list)
    seen = {}
    for actor, document, s, rev, eid, occurred, received, body in events:
        body = json.loads(body)
        action = body["action"]
        if action == "$visible":
            if (s, rev) == (surface, revision):
                token = body["impression_token"]
                previous = seen.get(token)
                if previous is None or occurred < previous:
                    seen[token] = occurred
            continue
        mapping = policies[s, rev]["actions"].get(action)
        if not _same_target(action, mapping, target, spec):
            continue
        # An occurrence is attributed to the impression token on its initial
        # confirmation. Organic observations and later corrections cannot turn an
        # unrelated decision into the owner, even if their visit IDs are reused.
        body.pop("visit_id", None)
        body["action"] = target
        by_document[actor, document].append(
            learning.Fact(actor, document, occurred, received, body, {}, 0, eid)
        )

    ranges = learning._coverage(conn, app, surface)
    starts = [lo for lo, _ in ranges]
    decisions = conn.execute(
        """SELECT created,actor,response,audit FROM decisions
           WHERE app=? AND surface=? AND policy_revision=? AND created<=?
           ORDER BY created,request_id""",
        (*scope, as_of),
    )
    records = []
    for created, actor, response_json, audit_json in decisions:
        counts["decisions"] += 1
        response, audit = json.loads(response_json), json.loads(audit_json)
        rewards = []
        for item, choice in zip(response["items"], audit["slots"], strict=True):
            if item["document_id"] != choice["document_id"]:
                raise ValueError(
                    "Stored VW choices disagree with the recorded decision"
                )
            token = item["impression_token"]
            start = seen.get(token)
            if start is None or start < created:
                counts["unseen"] += 1
                rewards.append(None)
                continue
            horizon = start + objective["window_seconds"]
            i = bisect_right(starts, start) - 1
            if horizon > as_of:
                counts["immature"] += 1
                rewards.append(None)
                continue
            if i < 0 or ranges[i][1] < horizon:
                counts["coverage_unknown"] += 1
                rewards.append(None)
                continue
            facts = by_document[actor, item["document_id"]]
            sample = {"cutoff": start, "visit_id": token}
            label = learning._label(sample, facts, {}, target, spec, horizon, as_of)
            if label is None:
                counts["already_held"] += 1
                rewards.append(None)
                continue
            rewards.append(label * spec["weight"])
            counts["observed"] += 1
            counts["positive_labels"] += label
        if any(r is not None for r in rewards):
            records.append({"actor": actor, "audit": audit, "rewards": rewards})
    return records, counts


def train(conn, app, surface, revision, as_of):
    """Store a candidate learned from observed, attributable feedback."""
    scope = (app, surface, revision)
    records, counts = _rewards(conn, scope, as_of)
    model = ranking.train_policy(records)
    info = {"scope": scope, "as_of": as_of, "counts": counts, "version": None}
    if model is None:
        return dict(info, status="insufficient_data")
    version = conn.execute(
        """SELECT COALESCE(MAX(version),0)+1 FROM vw_versions
           WHERE app=? AND surface=? AND policy_revision=?""",
        scope,
    ).fetchone()[0]
    info.update(status="trained", version=version, parent_version=_active(conn, scope))
    conn.execute(
        "INSERT INTO vw_versions VALUES (?,?,?,?,?,?,?)",
        (*scope, version, model, packed(info), as_of),
    )
    return info


def versions(conn, app, surface, revision):
    scope = (app, surface, revision)
    rows = conn.execute(
        """SELECT diagnostics FROM vw_versions WHERE app=? AND surface=? AND policy_revision=?
           AND model IS NOT NULL ORDER BY version""",
        scope,
    )
    return {
        "active": _active(conn, scope),
        "versions": [json.loads(r[0]) for r in rows],
    }


def _parent(conn, scope, version):
    row = conn.execute(
        """SELECT diagnostics FROM vw_versions WHERE app=? AND surface=? AND policy_revision=?
           AND version=? AND model IS NOT NULL""",
        (*scope, version),
    ).fetchone()
    if not row:
        raise ValueError("Unknown or unavailable VW version")
    return json.loads(row[0])["parent_version"]


def _activate(conn, scope, version):
    if version:
        conn.execute(
            "INSERT OR REPLACE INTO vw_active VALUES (?,?,?,?)", (*scope, version)
        )
    else:
        conn.execute(
            "DELETE FROM vw_active WHERE app=? AND surface=? AND policy_revision=?",
            scope,
        )
    return version


def promote(conn, app, surface, revision, version):
    scope = (app, surface, revision)
    parent = _parent(conn, scope, version)
    active = _active(conn, scope)
    if active == version:
        return active
    if active != parent:
        raise ValueError("Active VW model changed since training")
    return _activate(conn, scope, version)


def rollback(conn, app, surface, revision):
    scope = (app, surface, revision)
    active = _active(conn, scope)
    return _activate(conn, scope, _parent(conn, scope, active)) if active else 0
