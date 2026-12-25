"""Pure metrics. Undefined denominators and unknown evidence stay null."""

from collections import Counter
from itertools import groupby, pairwise
from math import ceil, fsum, isfinite, log, log2
from statistics import mean

import numpy as np


def ratio(n, d):
    return n / d if d else None


def avg(values):
    valid = [float(x) for x in values if x is not None]
    return mean(valid) if valid else None


def distribution(values):
    values = [x for x in values if x is not None]
    return {
        "n": len(values),
        "mean": avg(values),
        **{
            f"p{p}": float(np.percentile(values, p)) if values else None
            for p in (50, 95, 99)
        },
    }


def summarize(rows):
    """Macro means with independent sample counts. Don't silently impute missing labels."""
    keys = sorted(set().union(*(r.keys() for r in rows)))
    result = {}
    for key in keys:
        vals = [r[key] for r in rows if r.get(key) is not None]
        result[key] = {"mean": avg(vals), "n": len(vals)}
    return result


def ranking(ids, grades, k):
    """Exhaustively judged eligible inventory. Grade zero is an explicit judgment."""
    if k <= 0 or len(ids) != len(set(ids)) or set(ids) - set(grades):
        raise ValueError("invalid cutoff, duplicate IDs or unjudged results")
    if any(not isfinite(v) or not 0 <= v <= 30 for v in grades.values()):
        raise ValueError("grades must be finite in [0,30]")
    hits = [i for i, d in enumerate(ids[:k], 1) if grades[d] > 0]
    positives = sum(v > 0 for v in grades.values())

    def dcg(vals):
        return fsum((2**v - 1) / log2(i + 2) for i, v in enumerate(vals))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return {
        "ndcg": ratio(dcg(grades[d] for d in ids[:k]), ideal),
        "recall": ratio(len(hits), positives),
        "precision": len(hits) / k,
        "hit": int(bool(hits)) if positives else None,
        "mrr": (1 / hits[0] if hits else 0.0) if positives else None,
        "grade_regret": sum(sorted(grades.values(), reverse=True)[:k])
        - sum(grades[d] for d in ids[:k]),
    }


def signed_ndcg(ids, grades, k):
    """Valence-aware NDCG: positive grades add discounted gain; negative grades subtract it."""
    if k <= 0 or len(ids) != len(set(ids)) or set(ids) - set(grades):
        raise ValueError("invalid cutoff, duplicate IDs or unjudged results")
    if any(not isfinite(v) or not -30 <= v <= 30 for v in grades.values()):
        raise ValueError("signed grades must be finite in [-30,30]")

    def term(v, rank_idx):
        if v == 0:
            return 0.0
        mag = (2 ** abs(v) - 1) / log2(rank_idx + 2)
        return mag if v > 0 else -mag

    ideal = fsum(
        (2**v - 1) / log2(i + 2)
        for i, v in enumerate(sorted((v for v in grades.values() if v > 0), reverse=True)[:k])
    )
    return ratio(fsum(term(grades[d], i) for i, d in enumerate(ids[:k])), ideal)


def cluster_ndcg(ids, grades, clusters, k):
    """Credit only the first result per cluster. Ideal picks each cluster's best."""
    ideal = {}
    for doc, value in grades.items():
        key = clusters[doc]
        ideal[key] = max(ideal.get(key, 0), value)
    seen = set()
    gain = 0.0
    for i, doc in enumerate(ids[:k], 2):
        if clusters[doc] not in seen:
            gain += (2 ** grades[doc] - 1) / log2(i)
            seen.add(clusters[doc])
    return ratio(
        gain,
        fsum(
            (2**v - 1) / log2(i)
            for i, v in enumerate(sorted(ideal.values(), reverse=True)[:k], 2)
        ),
    )


def jaccard(a, b):
    return ratio(len(a & b), len(a | b))


def diversity(items, slots, info, k):
    n = len(items)
    groups = [i["cluster"] for i in items]
    distinct = len(set(groups))
    possible = min(k, info["eligible_clusters"])
    weights = info["interest_weights"]
    covered = {g for i in items for g in i["interests"]}
    pairs = n * (n - 1) // 2
    comparable = sum(s.get("comparable_pairs", i) for i, s in enumerate(slots[1:], 1))
    maximum = max(
        (s["max_similarity"] for s in slots[1:] if s["max_similarity"] is not None),
        default=None,
    )
    limit = info["options"].get("similarity", 0.9)
    return {
        "fill": n / k,
        "attainable_fill": ratio(n, min(k, info["eligible_count"])),
        "empty": int(not n),
        "distinct_clusters": distinct,
        "unique_cluster_ratio": ratio(distinct, n),
        "cluster_coverage": ratio(distinct, possible),
        "avoidable_repeats": min(n, possible) - distinct,
        "avoidable_repeat_rate": ratio(min(n, possible) - distinct, n),
        "max_run": max((sum(1 for _ in r) for _, r in groupby(groups)), default=0),
        "adjacent_repeat_rate": avg(a == b for a, b in pairwise(groups)),
        **{
            f"window_{w}_clusters": avg(
                len(set(groups[j : j + w])) for j in range(n - w + 1)
            )
            for w in (3, 5)
        },
        "pair_coverage": ratio(comparable, pairs),
        "ild": 1 - sum(s["similarity_sum"] for s in slots[1:]) / comparable
        if comparable
        else None,
        "max_pair_similarity": maximum,
        "near_duplicate": int(maximum >= limit) if maximum is not None else None,
        "adjacent_similarity": avg(s["adjacent_similarity"] for s in slots[1:]),
        "interest_coverage": ratio(len(covered), len(weights)),
        "weighted_interest_coverage": ratio(
            sum(weights[g] for g in covered), sum(weights.values())
        ),
        "unseen_in_log": avg(c["unseen"] for c in items),
        "unseen": avg(c["unseen"] for c in items) if info["history_complete"] else None,
        "uninteracted": avg(not c["interacted"] for c in items),
        "fresh": avg(c["fresh"] for c in items),
        "historical_novelty": avg(
            1 - c["interest_similarity"]
            for c in items
            if c["interest_similarity"] is not None
        ),
        "recent_novelty": avg(
            1 - c["recent_similarity"]
            for c in items
            if c["recent_similarity"] is not None
        ),
        "unexpected": avg(c["unexpected"] for c in items),
        "discovery_position_rate": avg(s["intent"] == "discovery" for s in slots),
        "entropy_bits": avg(s["entropy_bits"] for s in slots),
        "support_size": avg(int(s["support"], 16).bit_count() for s in slots),
    }


def catalog(universe, counts):
    values = sorted(counts.get(i, 0) for i in universe)
    n, total = len(values), sum(values)
    exposed = sum(v > 0 for v in values)
    return {
        "eligible": n,
        "exposed": exposed,
        "coverage": ratio(exposed, n),
        "zero_exposure_rate": ratio(n - exposed, n),
        "gini": ratio(
            sum((2 * i - n - 1) * v for i, v in enumerate(values, 1)), n * total
        ),
        "entropy_bits": -sum(v / total * log2(v / total) for v in values if v)
        if total
        else None,
        "top_1pct_share": ratio(sum(values[-ceil(n * 0.01) :]), total),
    }


def inter_user_overlap(feeds):
    """Mean intersection divided by mean union, without materializing all user pairs."""
    n = len(feeds)
    counts = Counter(i for ids in feeds for i in ids)
    shared = sum(c * (c - 1) // 2 for c in counts.values())
    return ratio(shared, (n - 1) * sum(counts.values()) - shared)


def prediction(labels, probabilities, base=None):
    from sklearn.metrics import average_precision_score

    if (
        len(labels) != len(probabilities)
        or any(y not in (0, 1) for y in labels)
        or any(not 0 <= p <= 1 for p in probabilities)
    ):
        raise ValueError("expected aligned binary outcomes and probabilities")
    if not labels:
        return {
            "n": 0,
            "log_loss": None,
            "brier": None,
            "pr_auc_ap": None,
            "calibration": [],
        }

    def loss(y, p):
        return -log(max(1e-15, p if y else 1 - p))

    pairs = list(zip(labels, probabilities, strict=True))
    ll = avg(loss(y, p) for y, p in pairs)
    bins = []
    for i in range(10):
        subset = [(y, p) for y, p in pairs if min(9, int(p * 10)) == i]
        if subset:
            bins.append(
                {
                    "lower": i / 10,
                    "n": len(subset),
                    "predicted": avg(p for _, p in subset),
                    "observed": avg(y for y, _ in subset),
                }
            )
    return {
        "n": len(labels),
        "positive_rate": avg(labels),
        "log_loss": ll,
        "brier": avg((y - p) ** 2 for y, p in pairs),
        "pr_auc_ap": float(average_precision_score(labels, probabilities))
        if len(set(labels)) > 1
        else None,
        "calibration": bins,
        "ece": sum(b["n"] * abs(b["predicted"] - b["observed"]) for b in bins)
        / len(labels),
        "gain_over_base": avg(loss(y, base) for y in labels) - ll
        if base is not None
        else None,
    }
