"""User-randomized intention-to-treat analysis and conditional slate diagnostics."""

import math
from collections import defaultdict
from statistics import variance

from scipy.stats import binomtest, t

from tiny_rec import feed, learning

from .metrics import avg, distribution, ratio


def effect(control, treatment, expected_control, *, margin=None, min_users=30):
    """Welch interval on one independent outcome per assigned actor, two-sided."""
    n, m = len(control), len(treatment)
    out = {
        "control_n": n,
        "treatment_n": m,
        "control_mean": avg(control),
        "treatment_mean": avg(treatment),
        "conclusion": "insufficient_evidence",
        "ci95": None,
        "mde80": None,
    }
    if not n + m:
        return out
    srm = float(binomtest(n, n + m, expected_control).pvalue)
    out["srm_p"] = srm
    if not n or not m:
        return out
    delta = avg(treatment) - avg(control)
    out.update(delta=delta, relative_lift=ratio(delta, abs(avg(control))))
    if min(n, m) < 2:
        return out
    a, b = variance(control) / n, variance(treatment) / m
    se = math.sqrt(a + b)
    if not se:
        return out
    df = (a + b) ** 2 / (a * a / (n - 1) + b * b / (m - 1))
    critical = float(t.ppf(0.975, df))
    lo, hi = delta - critical * se, delta + critical * se
    out.update(ci95=[lo, hi], mde80=(critical + 0.841621) * se)
    if min(n, m) < min_users or srm < 0.001:
        return out
    if margin is not None and -margin < lo and hi < margin:
        out["conclusion"] = "practically_equivalent"
    elif lo > 0:
        out["conclusion"] = "improvement"
    elif hi < 0:
        out["conclusion"] = "regression"
    return out


def trial(db, scope, policy, rows, as_of, margin=None):
    exp = policy.get("experiment")
    if not exp or not policy.get("objective"):
        return {"conclusion": "not_configured"}
    target = policy["objective"]["action"]
    spec = policy["actions"][target]
    first = {}
    versions = set()
    for r in rows:
        assignment = r["audit"].get("feed", {}).get("experiment")
        if not assignment or any(assignment.get(k) != v for k, v in exp.items()):
            return {"conclusion": "inconsistent_assignment"}
        actor = r["actor"]
        arm = assignment["arm"]
        if feed.experiment(policy, scope[0], actor, scope[1]) != assignment:
            return {"conclusion": "inconsistent_assignment"}
        if first.setdefault(actor, (arm, r["created"]))[0] != arm:
            return {"conclusion": "inconsistent_assignment"}
        versions.add((r["audit"]["model_version"], r["audit"]["logistic_version"]))
    ranges = learning.coverage(db, *scope)
    outcomes = defaultdict(list)
    for (actor, _), facts in learning.objective_facts(db, scope, policy, as_of).items():
        outcomes[actor].append(facts)
    groups = {"control": [], "treatment": []}
    missing = immature = 0
    for actor, (arm, start) in first.items():
        end = start + exp["window_seconds"]
        if end > as_of:
            immature += 1
        elif not any(a <= start and end <= b for a, b in ranges):
            missing += 1
        else:
            groups[arm].append(
                sum(
                    len(learning.acquisitions(facts, spec["kind"], start, end) or [])
                    for facts in outcomes[actor]
                )
            )
    result = effect(
        groups["control"], groups["treatment"], exp["control_fraction"], margin=margin
    )
    result["completion_by_arm"] = {
        arm: avg(v > 0 for v in values) for arm, values in groups.items()
    }
    result["total_by_arm"] = {arm: sum(values) for arm, values in groups.items()}
    result.update(
        assigned=len(first),
        immature=immature,
        coverage_unknown=missing,
        distinct_model_pairs=len(versions),
        experiment=exp["id"],
        objective=target,
    )
    if missing or immature or len(versions) != 1 or spec["weight"] == 0:
        result["conclusion"] = "insufficient_evidence"
    elif spec["weight"] < 0:
        result["conclusion"] = {
            "improvement": "regression",
            "regression": "improvement",
        }.get(result["conclusion"], result["conclusion"])
    result["desired_direction"] = "decrease" if spec["weight"] < 0 else "increase"
    return result


def off_policy(samples):
    """Exact ordered-slate importance weights. Require externally validated support.

    Each row is (slots, observed slate reward, target). Optional q_logged and
    v_target must be out-of-sample predictions in the same reward units.
    """
    weights = []
    rewards = []
    dr = []
    invalid = missing = 0
    for slots, reward, target in samples:
        if not target or target.get("support_verified") is not True:
            invalid += 1
            continue
        ps = target["conditional"]
        if len(ps) != len(slots) or any(not 0 <= p <= 1 for p in ps):
            raise ValueError("one target probability per recorded prefix is required")
        if any(
            "support" in s and int(s["support"], 16).bit_count() == 1 and p != 1
            for p, s in zip(ps, slots, strict=True)
        ):
            invalid += 1
            continue
        if reward is None:
            missing += 1
            continue
        if any(not 0 < s["probability"] <= 1 for s in slots):
            raise ValueError("invalid logging probability")
        logw = sum(
            math.log(p) - math.log(s["probability"])
            for p, s in zip(ps, slots, strict=True)
            if p
        )
        if logw > 340 and all(ps):
            invalid += 1
            continue
        w = math.exp(logw) if all(ps) else 0.0
        weights.append(w)
        rewards.append(w * reward)
        if "q_logged" in target and "v_target" in target:
            dr.append(target["v_target"] + w * (reward - target["q_logged"]))
    total = sum(weights)
    ess = ratio(1, sum((w / total) ** 2 for w in weights)) if total else None
    usable = bool(total) and not invalid and not missing
    return {
        "n": len(weights),
        "unsupported": invalid,
        "missing_rewards": missing,
        "weights": distribution(weights),
        "ess": ess,
        "largest_share": ratio(max(weights, default=0), total),
        "ips": avg(rewards) if usable else None,
        "snips": ratio(sum(rewards), total) if usable else None,
        "doubly_robust": avg(dr) if usable and len(dr) == len(weights) else None,
        "status": "diagnostic_only" if usable else "insufficient_evidence",
    }
