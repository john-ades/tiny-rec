"""Scope-qualified VW model lifecycle and closed-window feedback attribution."""

from __future__ import annotations

import json
from bisect import bisect_right

from . import learning, ranking, rollout, signals
from .store import loads, packed


def _active(conn, scope):
    row = conn.execute(
        "SELECT version FROM vw_active WHERE app=? AND surface=? AND policy_revision=?",
        scope,
    ).fetchone()
    return row[0] if row else 0


def _rewards(conn, scope, as_of, *, attribution=None, after=None, actor_filter=None):
    app, surface, _revision = scope
    policy = learning._policy(conn, scope)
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
    if not spec["weight"]:
        counts["zero_weight"] = True
    by_document = learning.objective_facts(conn, scope, policy, as_of, actor_filter)
    seen = dict(
        conn.execute(
            """SELECT token, MIN(occurred) FROM events
           WHERE app=? AND surface=? AND policy_revision=? AND effective=1
           AND received<=? AND occurred<=? AND json_extract(body,'$.action')='$visible'
           AND (? IS NULL OR actor=?) GROUP BY token""",
            (*scope, as_of, as_of, actor_filter, actor_filter),
        )
    )
    ranges = learning.coverage(conn, app, surface)
    starts = [lo for lo, _ in ranges]
    decisions = conn.execute(
        """SELECT created,actor,response,audit FROM decisions
           WHERE app=? AND surface=? AND policy_revision=? AND created<=? AND created>?
           AND (? IS NULL OR actor=?) ORDER BY created,request_id""",
        (
            *scope,
            as_of,
            after if after is not None else -float("inf"),
            actor_filter,
            actor_filter,
        ),
    )
    records = []
    for created, actor, response_json, audit_json in decisions:
        counts["decisions"] += 1
        response, audit = json.loads(response_json), loads(audit_json)
        test = audit.get("feed", {}).get("experiment")
        trial = audit.get("feed", {}).get("trial", {})
        if attribution is None and (
            (test and test["arm"] == "control") or trial.get("arm") == "control"
        ):
            counts["control_decisions"] = counts.get("control_decisions", 0) + 1
            continue
        rewards = []
        for item, choice in zip(response["items"], audit["slots"], strict=True):
            if item["document_id"] != choice["document_id"]:
                raise ValueError(
                    "Stored VW choices disagree with the recorded decision"
                )
            token = item["impression_token"]
            start = seen.get(token)
            if attribution is not None:
                attribution[token] = {
                    "visible": start
                    if start is not None and start >= created
                    else None,
                    "label": None,
                }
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
            label, at = learning._label(facts, spec["kind"], start, horizon, token)
            if label is None:
                counts["already_held"] += 1
                rewards.append(None)
                continue
            if attribution is not None:
                attribution[token].update(label=label, outcome_at=at)
            rewards.append(label * spec["weight"])
            counts["observed"] += 1
            counts["positive_labels"] += label
        if attribution is None and any(r is not None for r in rewards):
            records.append(
                {"created": created, "actor": actor, "audit": audit, "rewards": rewards}
            )
    return records, counts


def train(conn, app, surface, revision, as_of, *, mode="ccb"):
    """Store a candidate learned from observed, attributable feedback."""
    scope = (app, surface, revision)
    records, counts = _rewards(conn, scope, as_of)
    info = {"scope": scope, "as_of": as_of, "counts": counts, "version": None}
    info["mode"] = mode
    readers = set()
    if mode in ("signals", "personal"):
        rows, retained = signals.examples(records, training=True)
        info["retained"] = retained
        missing = signals.shortfalls(retained)
        if missing:
            return dict(info, status="insufficient_data", train_shortfalls=missing)
        if mode == "personal":
            readers = {row.actor for row in rows}
            info["reader_allowlist"] = True
        policy = learning._policy(conn, scope)
        objective = policy["objective"]["action"]
        info["signals"] = {
            "schema": signals.SCHEMA,
            "serializer": signals.SERIALIZER,
            "objective": objective,
            "personal": mode == "personal",
            "weight": policy["actions"][objective]["weight"],
            "base_rate": retained["actions"] / retained["examples"],
            "spaces": signals.support(rows),
        }
        with signals.fit(
            rows, info["signals"]["spaces"], personal=mode == "personal"
        ) as ws:
            model = ranking._save(ws)
    elif mode == "ccb":
        model = ranking.train_policy(records)
        if model is None:
            return dict(info, status="insufficient_data")
    else:
        raise ValueError("Unknown VW training mode")
    version = conn.execute(
        """SELECT COALESCE(MAX(version),0)+1 FROM vw_versions
           WHERE app=? AND surface=? AND policy_revision=?""",
        scope,
    ).fetchone()[0]
    info.update(
        status="trained",
        feature_version=ranking.FEATURE_VERSION,
        version=version,
        parent_version=_active(conn, scope),
    )
    conn.execute(
        "INSERT INTO vw_versions VALUES (?,?,?,?,?,?,?)",
        (*scope, version, model, packed(info), as_of),
    )
    if readers:
        rollout.register_readers(conn, scope, version, readers)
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
    if active != version and active != parent:
        raise ValueError("Active VW model changed since training")
    trial = conn.execute(
        f"SELECT status FROM adaptive_trials WHERE {rollout.WHERE} AND version=?",
        (*scope, version),
    ).fetchone()
    if trial and trial["status"] != "promoted":
        raise ValueError("Automatic candidate has not passed its randomized trial")
    rollout.freeze(conn, scope, "manual_promotion")
    if active == version:
        return active
    return _activate(conn, scope, version)


def rollback(conn, app, surface, revision):
    scope = (app, surface, revision)
    active = _active(conn, scope)
    rollout.freeze(conn, scope, "rollback")
    return _activate(conn, scope, _parent(conn, scope, active)) if active else 0
