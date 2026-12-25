"""One fixed enrollment interval. Count every assigned actor, including non-viewers."""

import json
from collections import defaultdict

import numpy as np

from . import learning, rollout
from .comparison import effect
from .store import loads

MIN_P95_BUDGET_MS = 38.0


def _guardrails(p95_ms, fill, negative_rate):
    """Compare the challenger (index 1) with the incumbent (index 0)."""
    limit = max(MIN_P95_BUDGET_MS, p95_ms[0] * 1.25 + 1)
    return {
        "p95_ms": p95_ms,
        "p95_limit_ms": limit,
        "fill": fill,
        "negative_rate": negative_rate,
        "guards": (
            p95_ms[1] <= limit
            and fill[1] >= fill[0] - 0.01
            and negative_rate[1] <= negative_rate[0] + 0.01
        ),
    }


def assess(db, scope, trial, policy, now):
    key = (*scope, trial["version"])
    assignments = {
        actor: (start, arm)
        for actor, start, arm in db.execute(
            f"SELECT actor,enrolled,treatment FROM adaptive_actors WHERE {rollout.WHERE} AND version=?",
            key,
        )
    }
    ranges = learning.coverage(db, *scope)
    by_actor = defaultdict(list)
    for (actor, _), facts in learning.objective_facts(db, scope, policy, now).items():
        by_actor[actor].append(facts)
    spec = policy["actions"][policy["objective"]["action"]]
    direction = 1 if spec["weight"] > 0 else -1
    groups = [[], []]
    missing = 0
    for actor, (start, arm) in assignments.items():
        end = start + trial["horizon"]
        if end > now or not any(lo <= start and end <= hi for lo, hi in ranges):
            missing += 1
        total = sum(
            len(learning.acquisitions(facts, spec["kind"], start, end) or [])
            for facts in by_actor[actor]
        )
        groups[arm].append(direction * total)
    result = effect(*groups, 1 - rollout.TREATMENT)
    result.update(coverage_missing=missing, direction=direction)
    if missing or not all(groups):
        return "inconclusive", result
    latencies = [[], []]
    fills = [[], []]
    negatives = [set(), set()]
    incumbent = rollout.load(db, scope, trial["parent"])
    meta = json.loads(incumbent["diagnostics"]) if incumbent else {}
    seen = set()
    inconsistent = False
    for actor, created, version, raw in db.execute(
        f"SELECT actor,created,vw_version,audit FROM decisions WHERE {rollout.WHERE} AND created>=? AND created<=?",
        (*scope, trial["started"], trial["ends"] + trial["horizon"]),
    ):
        if actor not in assignments:
            continue
        start, arm = assignments[actor]
        if not start <= created <= start + trial["horizon"]:
            continue
        audit = loads(raw)
        info = audit["feed"]
        if info.get("strategy") != "dense":
            continue
        expected = (
            trial["version"]
            if arm
            else rollout.actor_version(db, scope, trial["parent"], actor, meta)
        )
        if (
            info.get("trial")
            != {"version": trial["version"], "arm": "challenger" if arm else "control"}
            or version != expected
            or audit["logistic_version"] != trial["logistic"]
        ):
            inconsistent = True
        seen.add(actor)
        latencies[arm].append(audit["timing_ms"]["before_decision_write"])
        possible = min(info["requested"], info["eligible_count"])
        if possible:
            fills[arm].append(len(audit["slots"]) / possible)
    if inconsistent or seen != assignments.keys() or not all(fills):
        return "inconclusive", dict(result, inconsistent=True)
    for actor, t, body in db.execute(
        f"SELECT actor,occurred,body FROM events WHERE {rollout.WHERE} AND effective=1 AND received<=? AND occurred>=?",
        (*scope, now, trial["started"]),
    ):
        if actor not in assignments:
            continue
        start, arm = assignments[actor]
        event = json.loads(body)
        action = policy["actions"].get(event["action"], {})
        if (
            start <= t <= start + trial["horizon"]
            and action.get("weight", 0) < 0
            and event.get("value", True)
            and event.get("status") != "retracted"
        ):
            negatives[arm].add(actor)
    latency = [float(np.percentile(v, 95)) for v in latencies]
    fill = [float(np.mean(v)) for v in fills]
    negative = [
        len(bad) / len(group) for bad, group in zip(negatives, groups, strict=True)
    ]
    result.update(_guardrails(latency, fill, negative))
    if result["conclusion"] == "insufficient_evidence":
        return "inconclusive", result
    return (
        "promoted"
        if result["conclusion"] == "improvement" and result["guards"]
        else "rejected"
    ), result
