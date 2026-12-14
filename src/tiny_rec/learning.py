"""As-of visit snapshots and a versioned, app-local implicit-feedback scorer."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

CUTOFF_SECONDS = 10
FEATURE_SCHEMA = "visit-at-10s-v1"


def init_learning(conn):
    statements = (
        """CREATE TABLE IF NOT EXISTS scorers (
            app TEXT NOT NULL, surface TEXT NOT NULL, policy_revision INTEGER NOT NULL,
            version INTEGER NOT NULL, as_of REAL NOT NULL, status TEXT NOT NULL,
            artifact TEXT NOT NULL, report TEXT NOT NULL, incumbent INTEGER NOT NULL,
            PRIMARY KEY (app,surface,policy_revision,version))""",
        """CREATE TABLE IF NOT EXISTS scorer_activations (
            seq INTEGER PRIMARY KEY, app TEXT NOT NULL, surface TEXT NOT NULL,
            policy_revision INTEGER NOT NULL, version INTEGER NOT NULL)""",
        """CREATE INDEX IF NOT EXISTS idx_scorer_active ON scorer_activations
            (app,surface,policy_revision,seq DESC)""",
    )
    for statement in statements:
        conn.execute(statement)
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'"
    ).fetchone():
        conn.execute("""CREATE INDEX IF NOT EXISTS idx_learning_events
            ON events(app,surface,policy_revision,actor,document_id,received)""")


@dataclass
class Fact:
    actor: str
    document: str
    occurred: float
    received: float
    body: dict
    context: dict
    length: int
    event_id: str


def _policy(conn, scope):
    row = conn.execute(
        "SELECT body FROM policies WHERE app=? AND surface=? AND revision=?", scope
    ).fetchone()
    if row is None:
        raise ValueError("Unknown policy revision")
    return json.loads(row[0])


def _facts(conn, scope, as_of, actor=None, document=None):
    where = [
        "app=?",
        "surface=?",
        "policy_revision=?",
        "received<=?",
        "occurred<=?",
        "effective=1",
    ]
    params = [*scope, as_of, as_of]
    for field, value in (("actor", actor), ("document_id", document)):
        if value is not None:
            where.append(field + "=?")
            params.append(value)
    rows = conn.execute(
        """SELECT actor,document_id,occurred,received,body,decision_context,doc_length,event_id
        FROM events WHERE """
        + " AND ".join(where)
        + " ORDER BY received,occurred,event_id",
        params,
    )
    groups = defaultdict(list)
    for a, doc, occurred, received, body, context, length, eid in rows:
        groups[a, doc].append(
            Fact(
                a,
                doc,
                occurred,
                received,
                json.loads(body),
                json.loads(context) if context else {},
                length or 0,
                eid,
            )
        )
    return groups


def _snapshot(rows, anchor, policy):
    cutoff = anchor.occurred + CUTOFF_SECONDS
    if anchor.received > cutoff:
        return None
    rules = policy["actions"]
    parts = {}
    for f in rows:
        if not (anchor.occurred <= f.occurred <= cutoff and f.received <= cutoff):
            continue
        action = f.body["action"]
        spec = rules.get(action, {})
        if spec.get("kind") != "observation":
            continue
        if spec["reducer"] == "maximum":
            value = float(np.clip(f.body["value"] / spec["saturates_at"], 0, 1))
        else:
            value = 1.0
        parts[action] = max(parts.get(action, 0), value)
    features = {
        "doc_log_length": math.log1p(max(0, anchor.length)),
        "distinct_actions": len(parts),
    }
    fixed = 0.0
    for action, spec in rules.items():
        if spec["kind"] == "observation":
            features[f"obs:{action}:value"] = parts.get(action, 0)
            features[f"obs:{action}:seen"] = int(action in parts)
            fixed += parts.get(action, 0) * spec["weight"]
    for key in policy.get("context_matches", {}):
        value = anchor.context.get(key)
        if isinstance(value, str):
            features["context:" + key] = value
    return {
        "features": features,
        "fixed_contribution": float(np.clip(fixed, -1, 1)),
        "start": anchor.occurred,
        "cutoff": cutoff,
    }


def _scoped_visits(facts, policy):
    """An explicit visit ID takes precedence. A token can identify a single visit."""
    groups = defaultdict(list)
    token_visits = defaultdict(set)
    # Consume in receipt order. New visits discovered tomorrow must never
    # reassign measurements already used in yesterday's cutoff snapshot.
    for f in facts:
        if policy["actions"].get(f.body["action"], {}).get("kind") != "observation":
            continue
        visit, token = f.body.get("visit_id"), f.body.get("impression_token")
        if visit:
            if token:
                owners = token_visits[token]
                if (
                    owners == {token}
                    and visit != token
                    and token in groups
                    and f.received <= groups[token][0].occurred + CUTOFF_SECONDS
                ):
                    groups[visit].extend(groups.pop(token))
                    owners.remove(token)
                owners.add(visit)
            groups[visit].append(f)
        elif token:
            owners = token_visits[token]
            if not owners:
                owners.add(token)
            if len(owners) == 1:
                groups[next(iter(owners))].append(f)
    samples = []
    for vid, rows in groups.items():
        first = min(rows, key=lambda f: (f.received, f.occurred, f.event_id))
        snap = _snapshot(rows, first, policy)
        if snap is not None:
            snap.update(
                actor=first.actor,
                document_id=first.document,
                visit_id=vid,
                impression_token=first.body.get("impression_token"),
            )
            samples.append(snap)
    return samples, token_visits


def _owner(f, token_visits):
    if f.body.get("visit_id"):
        return f.body["visit_id"]
    token = f.body.get("impression_token")
    if token:
        owners = token_visits.get(token, {token})
        if len(owners) == 1:
            return next(iter(owners))
    return None


def objective_facts(conn, scope, policy, as_of, actor_filter=None):
    """One identity for outcomes across model training and evaluation.

    State follows its key even if another surface or action undoes it.
    An outside correction can revoke credit but cannot claim a local visit.
    """
    target = policy["objective"]["action"]
    spec = policy["actions"][target]
    weights = {}
    for surface, revision, body in conn.execute(
        "SELECT surface,revision,body FROM policies WHERE app=?", scope[:1]
    ):
        for name, rule in json.loads(body)["actions"].items():
            if rule["kind"] != spec["kind"]:
                continue
            matches = (
                rule["key"] == spec["key"]
                if spec["kind"] == "state"
                else name == target
            )
            if matches:
                weights[surface, revision, name] = rule["weight"]
    rows = conn.execute(
        """SELECT actor,document_id,surface,policy_revision,occurred,received,body,event_id
           FROM events WHERE app=? AND effective=1 AND occurred<=? AND received<=?
           AND (? IS NULL OR actor=?) ORDER BY occurred,received,event_id""",
        (scope[0], as_of, as_of, actor_filter, actor_filter),
    )
    groups = defaultdict(list)
    for actor, doc, surface, rev, at, received, raw, eid in rows:
        body = json.loads(raw)
        weight = weights.get((surface, rev, body["action"]))
        if weight is None:
            continue
        if policy["objective"].get("positive_weight_only"):
            # Project the state using the event's original rule. A low rating
            # must revoke a previous high rating, not disappear from history.
            body["value"] = body["value"] and weight > 0
        if (surface, rev) != scope[1:]:
            body.pop("visit_id", None)
            body.pop("impression_token", None)
        groups[actor, doc].append(Fact(actor, doc, at, received, body, {}, 0, eid))
    return groups


def acquisitions(
    facts: list[Fact],
    kind: str,
    start: float,
    end: float,
    display_token: str | None = None,
) -> list[Fact] | None:
    """New actions retained at the window end for one actor and document.
    A state already held at the start is not an acquisition opportunity.
    """

    def acquired(f: Fact) -> bool:
        # A display and its action can be delivered in one batch. Visit
        # predictions and unrelated events still require a strict time split.
        return f.occurred > start or (
            f.occurred == start
            and display_token is not None
            and f.body.get("impression_token") == display_token
        )

    known = [f for f in facts if f.occurred <= end]
    if kind == "state":
        held = None
        prior = max(
            (f for f in known if not acquired(f)),
            key=lambda f: f.body["state_revision"],
            default=None,
        )
        if prior and prior.body["value"]:
            return None
        revision = prior.body["state_revision"] if prior else 0
        for f in sorted(known, key=lambda f: f.body["state_revision"]):
            if f.body["state_revision"] > revision:
                held = (held or f) if f.body["value"] else None
        return [held] if held else []

    if kind == "outcome":
        # Keep only the first confirmation of each still-confirmed occurrence.
        occurrences = defaultdict(list)
        for f in known:
            occurrences[f.body["occurrence_id"]].append(f)
        known = []
        for records in occurrences.values():
            records.sort(key=lambda f: f.body["occurrence_revision"])
            if records[-1].body["status"] == "confirmed":
                known.append(
                    next(f for f in records if f.body["status"] == "confirmed")
                )
    return [f for f in known if acquired(f)]


def _label(
    facts: list[Fact],
    kind: str,
    start: float,
    end: float,
    owner: str,
    visits: dict | None = None,
) -> tuple[int | None, float | None]:
    """Return credit and acquisition time. Missing evidence is not a negative."""

    def linked(f):
        return (
            _owner(f, visits) if visits is not None else f.body.get("impression_token")
        )

    new = acquisitions(facts, kind, start, end, owner if visits is None else None)
    if new is None:
        return None, None
    at = min((f.occurred for f in new if linked(f) == owner), default=None)
    if kind != "observation" and at is None and any(linked(f) is None for f in new):
        return None, None
    return int(at is not None), at


def coverage(conn, app, surface, revision=None):
    """Merge touching telemetry intervals. Experiment coverage includes organic activity."""
    if revision is None:
        rows = conn.execute(
            "SELECT start,end FROM coverage WHERE app=? AND surface=? ORDER BY start",
            (app, surface),
        )
    else:
        rows = conn.execute(
            "SELECT start,end FROM experiment_coverage WHERE app=? AND surface=? AND revision=? ORDER BY start",
            (app, surface, revision),
        )
    ranges = []
    for lo, hi in rows:
        if ranges and lo <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(hi, ranges[-1][1]))
        else:
            ranges.append((lo, hi))
    return ranges


def _data(conn, scope, as_of):
    policy = _policy(conn, scope)
    objective = policy.get("objective")
    if not objective:
        return [], {}
    ranges = coverage(conn, *scope[:2])
    starts = [x[0] for x in ranges]
    complete = []
    counts = {"unknown_coverage": 0, "immature": 0, "ineligible_or_unattributed": 0}
    outcomes = objective_facts(conn, scope, policy, as_of)
    kind = policy["actions"][objective["action"]]["kind"]
    for key, facts in _facts(conn, scope, as_of).items():
        samples, owners = _scoped_visits(facts, policy)
        for sample in samples:
            cutoff = sample["cutoff"]
            horizon = cutoff + objective["window_seconds"]
            sample["horizon"] = horizon
            if horizon > as_of:
                counts["immature"] += 1
                continue
            i = bisect_right(starts, cutoff) - 1
            if i < 0 or ranges[i][1] < horizon:
                counts["unknown_coverage"] += 1
                continue
            label, _ = _label(
                outcomes[key], kind, cutoff, horizon, sample["visit_id"], owners
            )
            if label is None:
                counts["ineligible_or_unattributed"] += 1
                continue
            sample["label"] = label
            complete.append(sample)
    complete.sort(
        key=lambda r: (r["cutoff"], r["actor"], r["document_id"], r["visit_id"])
    )
    return complete, counts


def visits(conn, app, surface, policy_revision, as_of):
    """Mature, coverage-confirmed opportunities with labels and as-of features."""
    return _data(conn, (app, surface, policy_revision), as_of)[0]


def _fit(rows):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(r["features"] for r in rows)
    scaler = StandardScaler(with_mean=False)
    matrix = scaler.fit_transform(matrix)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300)
    # Cap each actor's combined training influence at the median actor volume.
    # A heavy visitor can still supply distinct contexts and outcomes.
    _, groups, counts = np.unique(
        [r["actor"] for r in rows], return_inverse=True, return_counts=True
    )
    weights = np.minimum(1.0, np.median(counts) / counts[groups])
    model.fit(matrix, [r["label"] for r in rows], sample_weight=weights)
    # Inference needs only the frozen coefficients in unscaled feature units.
    return {
        "coef": dict(
            zip(
                vectorizer.feature_names_,
                (model.coef_[0] / scaler.scale_).tolist(),
                strict=True,
            )
        ),
        "intercept": float(model.intercept_[0]),
        "C": model.C,
    }


def _terms(model, row):
    terms = {}
    for k, v in row["features"].items():
        if isinstance(v, str):
            terms[f"{k}={v}"] = model["coef"].get(f"{k}={v}", 0.0)
        else:
            terms[k] = model["coef"].get(k, 0.0) * v
    return terms


def _predict(model, row):
    total = model["intercept"] + sum(_terms(model, row).values())
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, total))))


def _active_version(conn, scope):
    row = conn.execute(
        """SELECT version FROM scorer_activations
        WHERE app=? AND surface=? AND policy_revision=? ORDER BY seq DESC LIMIT 1""",
        scope,
    ).fetchone()
    return row[0] if row else 0


def active_version(conn, app, surface, policy_revision):
    """Zero denotes the configured rules."""
    return _active_version(conn, (app, surface, policy_revision))


def _artifact(conn, scope, version):
    if not version:
        return None
    row = conn.execute(
        """SELECT artifact FROM scorers WHERE app=? AND surface=?
                          AND policy_revision=? AND version=?""",
        (*scope, version),
    ).fetchone()
    if not row:
        raise ValueError("Unknown scorer version")
    return json.loads(row[0])


def train(conn, app, surface, policy_revision, as_of):
    """Fit a candidate on covered, mature visits. Serving changes only on promotion."""
    scope = (app, surface, policy_revision)
    rows, counts = _data(conn, scope, as_of)
    total = len(rows)
    positive = sum(r["label"] for r in rows)
    users = len({r["actor"] for r in rows})
    counts.update(total=total, positive=positive, users=users)
    info = {"scope": scope, "as_of": as_of, "counts": counts, "version": None}
    if total < 30 or users < 8 or min(positive, total - positive) < 5:
        return dict(info, status="insufficient")

    artifact = {
        "feature_schema": FEATURE_SCHEMA,
        "model": _fit(rows),
        "base_rate": positive / total,
        "cutoff_seconds": CUTOFF_SECONDS,
    }
    version = conn.execute(
        """SELECT COALESCE(MAX(version),0)+1 FROM scorers
           WHERE app=? AND surface=? AND policy_revision=?""",
        scope,
    ).fetchone()[0]
    info.update(version=version, status="trained")
    conn.execute(
        "INSERT INTO scorers VALUES (?,?,?,?,?,?,?,?,?)",
        (
            *scope,
            version,
            as_of,
            "trained",
            json.dumps(artifact),
            json.dumps(info),
            _active_version(conn, scope),
        ),
    )
    return info


def _activate(conn, scope, version):
    conn.execute(
        """INSERT INTO scorer_activations(app,surface,policy_revision,version)
                    VALUES (?,?,?,?)""",
        (*scope, version),
    )
    return version


def promote(conn, app, surface, policy_revision, version):
    scope = app, surface, policy_revision
    row = conn.execute(
        """SELECT status,incumbent FROM scorers WHERE app=? AND surface=?
                          AND policy_revision=? AND version=?""",
        (*scope, version),
    ).fetchone()
    if not row or row[0] not in ("trained", "eligible"):
        raise ValueError("Unknown or unavailable scorer version")
    active = _active_version(conn, scope)
    if active == version:
        return version
    if active != row[1]:
        raise ValueError("Active scorer changed since training")
    return _activate(conn, scope, version)


def rollback(conn, app, surface, policy_revision):
    scope = app, surface, policy_revision
    active = _active_version(conn, scope)
    if not active:
        return 0
    row = conn.execute(
        """SELECT incumbent FROM scorers WHERE app=? AND surface=?
                          AND policy_revision=? AND version=?""",
        (*scope, active),
    ).fetchone()
    return _activate(conn, scope, row[0])


def versions(conn, app, surface, policy_revision):
    scope = app, surface, policy_revision
    reports = conn.execute(
        """SELECT report FROM scorers WHERE app=? AND surface=?
                              AND policy_revision=? ORDER BY version""",
        scope,
    )
    return {
        "active": _active_version(conn, scope),
        "versions": [json.loads(r[0]) for r in reports],
    }


def _score(snap, artifact, version, weight):
    result = dict(
        snap,
        version=version or None,
        probability=None,
        base_rate=None,
        contribution=snap["fixed_contribution"],
    )
    if artifact:
        p = _predict(artifact["model"], snap)
        result.update(
            probability=p,
            base_rate=artifact["base_rate"],
            intercept=artifact["model"]["intercept"],
            log_odds_terms=_terms(artifact["model"], snap),
            contribution=weight
            * float(np.clip(2 * (p - artifact["base_rate"]), -1, 1)),
        )
    return result


def _scores(conn, scope, actor, as_of, version, document=None):
    if version is None:
        version = _active_version(conn, scope)
    artifact = _artifact(conn, scope, version)
    policy = _policy(conn, scope)
    weight = (
        policy["actions"][policy["objective"]["action"]]["weight"] if artifact else 0
    )
    results = []
    for facts in _facts(conn, scope, as_of, actor, document).values():
        snapshots, _ = _scoped_visits(facts, policy)
        results.extend(
            _score(s, artifact, version, weight)
            for s in snapshots
            if s["cutoff"] <= as_of
        )
    return sorted(results, key=lambda s: (s["cutoff"], s["visit_id"]))


def score_actor(conn, app, surface, policy_revision, actor, as_of, *, version=None):
    return _scores(conn, (app, surface, policy_revision), actor, as_of, version)


def score_visit(
    conn,
    app,
    surface,
    policy_revision,
    actor,
    document_id,
    visit_id,
    as_of,
    *,
    version=None,
):
    scored = _scores(
        conn, (app, surface, policy_revision), actor, as_of, version, document_id
    )
    exact = [s for s in scored if s["visit_id"] == visit_id]
    by_token = [s for s in scored if s["impression_token"] == visit_id]
    return exact[0] if exact else by_token[0] if len(by_token) == 1 else None
