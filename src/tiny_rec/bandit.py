"""Scope-qualified VW model lifecycle and closed-window feedback attribution."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager

from . import learning, ranking
from .store import packed


@contextmanager
def _transaction(conn, *, write):
    # Commands may already be composing a transaction with a coverage update.
    if conn.in_transaction:
        conn.execute("SAVEPOINT bandit_update")
        try:
            yield
        except BaseException:
            conn.execute("ROLLBACK TO bandit_update")
            raise
        finally:
            conn.execute("RELEASE bandit_update")
    else:
        with conn:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield


def _active(conn, scope):
    row = conn.execute(
        """SELECT v.version,v.model,v.diagnostics FROM vw_active a JOIN vw_versions v
           USING(app,surface,policy_revision,version)
           WHERE a.app=? AND a.surface=? AND a.policy_revision=?""",
        scope,
    ).fetchone()
    return row if row else (0, None, "{}")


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
                if previous is None or occurred < previous[0]:
                    seen[token] = (occurred, received)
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
        """SELECT request_id,created,actor,response,audit FROM decisions
           WHERE app=? AND surface=? AND policy_revision=? AND created<=?
           ORDER BY created,request_id""",
        (*scope, as_of),
    )
    records = []
    for request_id, created, actor, response_json, audit_json in decisions:
        counts["decisions"] += 1
        response, audit = json.loads(response_json), json.loads(audit_json)
        rewards = []
        known_at = created
        for item, choice in zip(response["items"], audit["slots"], strict=True):
            if item["document_id"] != choice["document_id"]:
                raise ValueError(
                    "Stored VW choices disagree with the recorded decision"
                )
            token = item["impression_token"]
            exposure = seen.get(token)
            if exposure is None or exposure[0] < created:
                counts["unseen"] += 1
                rewards.append(None)
                continue
            start, visible_received = exposure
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
            known_at = max(
                known_at,
                horizon,
                visible_received,
                max((f.received for f in facts if f.occurred <= horizon), default=0),
            )
            counts["observed"] += 1
            counts["positive_labels"] += label
        if any(r is not None for r in rewards):
            records.append(
                {
                    "actor": actor,
                    "request_id": request_id,
                    "decided_at": created,
                    "matured_at": known_at,
                    "audit": audit,
                    "rewards": rewards,
                }
            )
    return records, counts


def _last_review(conn, scope):
    return tuple(
        conn.execute(
            """SELECT MAX(version),MAX(created) FROM vw_versions
                                WHERE app=? AND surface=? AND policy_revision=?""",
            scope,
        ).fetchone()
    )


def update(conn, app, surface, revision, as_of, seed=42):
    """Train on a consistent snapshot, then compare and swap the serving pointer."""
    scope = (app, surface, revision)
    with _transaction(conn, write=False):
        active, incumbent, _ = _active(conn, scope)
        latest_version, previous_review = _last_review(conn, scope)
        info = {
            "active": active,
            "version": None,
            "as_of": as_of,
            "parent_version": active,
        }
        if previous_review is not None and as_of <= previous_review:
            return dict(info, status="no_new_data")
        records, counts = _rewards(conn, scope, as_of)

    if previous_review is not None and not any(
        r["decided_at"] > previous_review for r in records
    ):
        return dict(info, counts=counts, status="no_new_data")
    model, diagnostics = ranking.validated_vw_update(
        records, model=incumbent, seed=seed, evaluation_after=previous_review
    )
    result = {**info, **diagnostics, "counts": counts}
    if diagnostics["status"] == "insufficient_data":
        return result
    with _transaction(conn, write=True):
        current = _active(conn, scope)[0]
        if current != active or _last_review(conn, scope) != (
            latest_version,
            previous_review,
        ):
            return dict(result, status="superseded", active=current)
        version = (latest_version or 0) + 1
        result.update(version=version)
        if model:
            result.update(
                active=version, model_sha256=hashlib.sha256(model).hexdigest()
            )
        conn.execute(
            "INSERT INTO vw_versions VALUES (?,?,?,?,?,?,?)",
            (*scope, version, model, packed(result), as_of),
        )
        if model:
            conn.execute(
                "INSERT OR REPLACE INTO vw_active VALUES (?,?,?,?)", (*scope, version)
            )
    return result


def versions(conn, app, surface, revision):
    scope = app, surface, revision
    rows = conn.execute(
        """SELECT diagnostics FROM vw_versions WHERE app=? AND surface=?
                           AND policy_revision=? ORDER BY version""",
        scope,
    )
    return {
        "active": _active(conn, scope)[0],
        "versions": [json.loads(r[0]) for r in rows],
    }


def status(conn, app, surface, revision):
    history = versions(conn, app, surface, revision)
    return {
        "active": history["active"],
        "latest": history["versions"][-1] if history["versions"] else None,
    }


def rollback(conn, app, surface, revision):
    scope = app, surface, revision
    with _transaction(conn, write=True):
        active, _, details = _active(conn, scope)
        if not active:
            return 0
        parent = json.loads(details)["parent_version"]
        if parent:
            conn.execute(
                "UPDATE vw_active SET version=? WHERE app=? AND surface=? AND policy_revision=?",
                (parent, *scope),
            )
        else:
            conn.execute(
                "DELETE FROM vw_active WHERE app=? AND surface=? AND policy_revision=?",
                scope,
            )
        return parent
