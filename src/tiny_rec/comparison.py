"""The offline evaluator and automatic gates use identical uncertainty estimates."""

import math
from statistics import mean as avg
from statistics import variance

import numpy as np
from scipy.stats import binomtest, t


def effect(control, treatment, expected_control, *, margin=None, min_users=30):
    """Welch interval on one independent outcome per assigned actor, two-sided."""
    n, m = len(control), len(treatment)
    out = {
        "control_n": n,
        "treatment_n": m,
        "control_mean": (avg(control) if control else None),
        "treatment_mean": (avg(treatment) if treatment else None),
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
    out.update(
        delta=delta, relative_lift=delta / abs(avg(control)) if avg(control) else None
    )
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


def paired(deltas, actors):
    """Paired card-weighted loss difference, resampling whole actors."""
    ids = np.unique(actors, return_inverse=True)[1]
    sizes = np.bincount(ids)
    sums = np.bincount(ids, weights=deltas)
    interval = None
    if len(sizes) >= 10:
        rng = np.random.default_rng(17)
        draws = []
        for _ in range(500):
            idx = rng.integers(len(sizes), size=len(sizes))
            draws.append(sums[idx].sum() / sizes[idx].sum())
        interval = np.quantile(draws, [0.025, 0.975]).tolist()
    return {
        "loss_minus_signals": float(np.mean(deltas)),
        "actor_bootstrap_95": interval,
        "actors_worse_with_signals": int(sum(sums < 0)),
    }
