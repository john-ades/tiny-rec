"""As-of visit snapshots and a versioned, app-local implicit-feedback scorer."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

CUTOFF_SECONDS = 10
FEATURE_SCHEMA = "visit-at-10s-v1"
MIN_GAIN = 0.02
MAX_CALIBRATION_ERROR = 0.10
EPSILON = 1e-12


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


def _label(sample, facts, token_visits, objective, spec, horizon, knowledge):
    """One linked acquisition per visit, retaining its state at the window end."""
    cutoff, visit = sample["cutoff"], sample["visit_id"]
    known = [
        f
        for f in facts
        if f.body["action"] == objective
        and f.occurred <= horizon
        and f.received <= knowledge
    ]
    if spec["kind"] == "state":
        prior = [f for f in known if f.occurred <= cutoff]
        current = max(prior, key=lambda f: f.body["state_revision"], default=None)
        if current is not None and current.body["value"]:
            return None  # Already held the target preference at prediction time.
        held_by = None
        for f in sorted(
            (f for f in known if f.occurred > cutoff),
            key=lambda f: f.body["state_revision"],
        ):
            if current and f.body["state_revision"] <= current.body["state_revision"]:
                continue
            if not f.body["value"]:
                held_by = None
            elif not current or not current.body["value"]:
                held_by = _owner(f, token_visits)
            current = f
        if current and current.body["value"] and held_by is None:
            return None
        return int(held_by == visit)
    if spec["kind"] == "outcome":
        occurrences = defaultdict(list)
        for f in known:
            occurrences[f.body["occurrence_id"]].append(f)
        ambiguous = False
        for records in occurrences.values():
            latest = max(records, key=lambda f: f.body["occurrence_revision"])
            confirmed = [f for f in records if f.body["status"] == "confirmed"]
            if not confirmed or latest.body["status"] != "confirmed":
                continue
            origin = min(confirmed, key=lambda f: f.body["occurrence_revision"])
            if origin.occurred > cutoff:
                owner = _owner(origin, token_visits)
                if owner == visit:
                    return 1
                ambiguous |= owner is None
        return None if ambiguous else 0
    return int(
        any(f.occurred > cutoff and _owner(f, token_visits) == visit for f in known)
    )


def _coverage(conn, app, surface):
    ranges = []
    for lo, hi in conn.execute(
        "SELECT start,end FROM coverage WHERE app=? AND surface=? ORDER BY start",
        (app, surface),
    ):
        if ranges and lo <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(hi, ranges[-1][1]))
        else:
            ranges.append((lo, hi))
    return ranges


def _other_objective_facts(conn, scope, policy, as_of):
    """State keys live across surfaces. A reversal can arrive under a newer policy."""
    app = scope[0]
    objective = policy["objective"]["action"]
    desired = policy["actions"][objective]
    result = defaultdict(list)
    if desired["kind"] not in ("state", "outcome"):
        return result
    configs = conn.execute(
        "SELECT surface,revision,body FROM policies WHERE app=? AND NOT (surface=? AND revision=?)",
        scope,
    ).fetchall()
    for other_surface, other_revision, raw in configs:
        for name, spec in json.loads(raw)["actions"].items():
            if spec["kind"] != desired["kind"]:
                continue
            if desired["kind"] == "state" and spec["key"] != desired["key"]:
                continue
            if desired["kind"] == "outcome" and name != objective:
                continue
            rows = conn.execute(
                """SELECT actor,document_id,occurred,received,body,event_id FROM events
                   WHERE app=? AND surface=? AND policy_revision=? AND effective=1 AND received<=?
                   AND occurred<=? AND json_extract(body,'$.action')=?""",
                (app, other_surface, other_revision, as_of, as_of, name),
            )
            for actor, doc, occurred, received, body, event_id in rows:
                event = json.loads(body)
                event["action"] = objective
                # Visit IDs can overlap between surfaces; only a change in the
                # same decision scope earns credit. Revisions still take effect.
                event.pop("visit_id", None)
                event.pop("impression_token", None)
                result[actor, doc].append(
                    Fact(actor, doc, occurred, received, event, {}, 0, event_id)
                )
    return result


def _data(conn, scope, as_of):
    policy = _policy(conn, scope)
    objective = policy.get("objective")
    if not objective:
        return [], {}
    ranges = _coverage(conn, scope[0], scope[1])
    starts = [x[0] for x in ranges]
    complete = []
    counts = {"unknown_coverage": 0, "immature": 0, "ineligible_or_unattributed": 0}
    extra = _other_objective_facts(conn, scope, policy, as_of)
    for key, facts in _facts(conn, scope, as_of).items():
        target = objective["action"]
        outcomes = [f for f in facts if f.body["action"] == target] + extra.get(key, [])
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
            spec = policy["actions"][target]
            label = _label(sample, outcomes, owners, target, spec, horizon, as_of)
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


def _fit(rows, regularization, only_rule=False):
    inputs = [_inputs(r, only_rule) for r in rows]
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(inputs)
    scaler = StandardScaler(with_mean=False)
    matrix = scaler.fit_transform(matrix)
    model = LogisticRegression(C=regularization, solver="lbfgs", max_iter=300)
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
            zip(vectorizer.feature_names_, (model.coef_[0] / scaler.scale_).tolist())
        ),
        "intercept": float(model.intercept_[0]),
        "C": regularization,
        "rule": only_rule,
    }


def _inputs(row, only_rule):
    if only_rule:
        return {"fixed": row["fixed_contribution"]}
    return row["features"]


def _terms(model, row):
    terms = {}
    for k, v in _inputs(row, model["rule"]).items():
        if isinstance(v, str):
            terms[f"{k}={v}"] = model["coef"].get(f"{k}={v}", 0.0)
        else:
            terms[k] = model["coef"].get(k, 0.0) * v
    return terms


def _predict(model, row):
    total = model["intercept"] + sum(_terms(model, row).values())
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, total))))


def _loss(labels, prob):
    p = np.clip(prob, EPSILON, 1 - EPSILON)
    return -np.where(labels, np.log(p), np.log1p(-p))


def _select(train_rows, tune_rows, rule=False):
    labels = np.array([r["label"] for r in tune_rows])
    candidates = [_fit(train_rows, c, rule) for c in (0.1, 1.0, 10.0)]
    return min(
        candidates,
        key=lambda m: _loss(labels, [_predict(m, r) for r in tune_rows]).mean(),
    )


def _calibration(labels, ps):
    bins = []
    for i in range(10):
        selected = (ps >= i / 10) & (ps < (i + 1) / 10 if i < 9 else ps <= 1)
        if np.any(selected):
            bins.append(
                {
                    "n": int(selected.sum()),
                    "predicted": float(ps[selected].mean()),
                    "observed": float(labels[selected].mean()),
                }
            )
    error = sum(b["n"] * abs(b["predicted"] - b["observed"]) for b in bins) / len(
        labels
    )
    return bins, error


def _intervals(losses, actors, seed):
    """Paired visit-average gain with actor clusters sampled intact."""
    names = sorted(set(actors))
    offset = {name: i for i, name in enumerate(names)}
    groups = np.array([offset[name] for name in actors])
    n_each = np.bincount(groups)
    rng = np.random.default_rng(seed)
    sums = {
        k: np.bincount(groups, weights=v - losses["model"])
        for k, v in losses.items()
        if k != "model"
    }
    draws = defaultdict(list)
    for _ in range(500):
        sample = rng.integers(0, len(names), len(names))
        size = n_each[sample].sum()
        for k, gain in sums.items():
            draws[k].append(gain[sample].sum() / size)
    return {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in draws.items()}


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


def _summary(rows):
    return {
        "n": len(rows),
        "positive": sum(r["label"] for r in rows),
        "users": len({r["actor"] for r in rows}),
    }


def train(conn, app, surface, policy_revision, as_of, *, seed=42):
    scope = app, surface, policy_revision
    samples, counts = _data(conn, scope, as_of)
    total = len(samples)
    counts.update(total=total, train=0, tune=0, test=0)
    report = {
        "status": "insufficient",
        "version": None,
        "as_of": as_of,
        "scope": list(scope),
        "counts": counts,
        "metrics": {},
        "reasons": [],
    }
    if total < 3:
        report["reasons"].append("too_few_mature_visits")
        return report
    last = conn.execute(
        """SELECT MAX(as_of) FROM scorers WHERE app=? AND surface=?
                           AND policy_revision=?""",
        scope,
    ).fetchone()[0]
    tune_start = samples[int(total * 0.60)]["cutoff"]
    test_start = samples[int(total * 0.80)]["cutoff"]
    if last is not None:
        test_start = max(test_start, last + 0.000001)
    testing = [s for s in samples if s["cutoff"] >= test_start]
    if last is not None and not testing:
        report.update(status="no_new_data", reasons=["fresh_test_window_required"])
        return report
    # Reconstruct the actual earlier ledgers. A delayed receipt or later correction
    # can revise a label but cannot change what the simulated trainer knew.
    training = _data(conn, scope, math.nextafter(tune_start, -math.inf))[0]
    tuning = [
        s
        for s in _data(conn, scope, math.nextafter(test_start, -math.inf))[0]
        if s["cutoff"] >= tune_start
    ]
    counts.update(train=len(training), tune=len(tuning), test=len(testing))
    report["periods"] = {
        "tune_start": tune_start,
        "test_start": test_start,
        "split_summary": {
            k: _summary(rows)
            for k, rows in (("train", training), ("tune", tuning), ("test", testing))
        },
    }
    for name, rows, min_rows, min_users, min_class in (
        ("train", training, 30, 8, 5),
        ("tune", tuning, 20, 6, 2),
        ("test", testing, 20, 6, 2),
    ):
        group = _summary(rows)
        if (
            len(rows) < min_rows
            or group["users"] < min_users
            or min(group["positive"], len(rows) - group["positive"]) < min_class
        ):
            report["reasons"].append(f"insufficient_{name}_support")
    if report["reasons"]:
        return report

    model = _select(training, tuning)
    fixed = _select(training, tuning, rule=True)
    base_rate = float(np.mean([s["label"] for s in training]))
    labels = np.array([s["label"] for s in testing])
    probabilities = {
        "model": np.array([_predict(model, s) for s in testing]),
        "base_rate": np.full(len(testing), base_rate),
        "fixed": np.array([_predict(fixed, s) for s in testing]),
    }
    incumbent_version = _active_version(conn, scope)
    incumbent = _artifact(conn, scope, incumbent_version)
    if incumbent:
        probabilities["incumbent"] = np.array(
            [_predict(incumbent["model"], s) for s in testing]
        )
    losses = {k: _loss(labels, p) for k, p in probabilities.items()}
    scores = {k: float(v.mean()) for k, v in losses.items()}
    relative = {
        k: (v - scores["model"]) / max(EPSILON, v)
        for k, v in scores.items()
        if k != "model"
    }
    intervals = _intervals(losses, [s["actor"] for s in testing], seed)
    bins, ece = _calibration(labels, probabilities["model"])
    report["metrics"] = {
        "log_loss": scores,
        "relative_gain": relative,
        "gain_ci95": intervals,
        "calibration": bins,
        "calibration_error": ece,
        "base_rate": base_rate,
        "test_actors": report["periods"]["split_summary"]["test"]["users"],
        "C": model["C"],
    }
    for reference, gain in relative.items():
        if gain < MIN_GAIN or intervals[reference][0] <= 0:
            report["reasons"].append(f"no_clear_gain_over_{reference}")
    if ece > MAX_CALIBRATION_ERROR:
        report["reasons"].append("calibration_error_above_gate")
    report["status"] = "rejected" if report["reasons"] else "eligible"
    report["gate"] = {
        "min_relative_log_loss_gain": MIN_GAIN,
        "min_lower_95_percent_gain": 0.0,
        "max_expected_calibration_error": MAX_CALIBRATION_ERROR,
    }
    report["feature_schema"] = FEATURE_SCHEMA
    report["estimator"] = {
        "family": "L2 logistic regression",
        "C": model["C"],
        "intercept": model["intercept"],
        "coefficients": model["coef"],
    }
    artifact = {
        "feature_schema": FEATURE_SCHEMA,
        "model": model,
        "base_rate": base_rate,
        "fixed_calibrator": fixed,
        "cutoff_seconds": CUTOFF_SECONDS,
    }
    row = conn.execute(
        """SELECT COALESCE(MAX(version),0)+1 FROM scorers
                          WHERE app=? AND surface=? AND policy_revision=?""",
        scope,
    ).fetchone()
    report["version"] = row[0]
    conn.execute(
        "INSERT INTO scorers VALUES (?,?,?,?,?,?,?,?,?)",
        (
            *scope,
            row[0],
            as_of,
            report["status"],
            json.dumps(artifact),
            json.dumps(report),
            incumbent_version,
        ),
    )
    return report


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
    if not row or row[0] != "eligible":
        raise ValueError("Candidate has not passed the release gates")
    active = _active_version(conn, scope)
    if active == version:
        return version
    if active != row[1]:
        raise ValueError("Candidate was evaluated against a different incumbent")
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


def _score(snap, artifact, version):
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
            contribution=float(np.clip(2 * (p - artifact["base_rate"]), -1, 1)),
        )
    return result


def _scores(conn, scope, actor, as_of, version, document=None):
    if version is None:
        version = _active_version(conn, scope)
    artifact = _artifact(conn, scope, version)
    policy = _policy(conn, scope)
    results = []
    for facts in _facts(conn, scope, as_of, actor, document).values():
        snapshots, _ = _scoped_visits(facts, policy)
        results.extend(
            _score(s, artifact, version) for s in snapshots if s["cutoff"] <= as_of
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
