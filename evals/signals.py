"""Out-of-time predictive checks on visible, mature cards. Never activate a model."""

import random
from collections import Counter
from dataclasses import replace

import numpy as np

from tiny_rec import bandit, signals

from .metrics import prediction


def _predict(train, test, spaces, **options):
    with signals.fit(train, spaces, **options) as ws:
        return [
            signals.predict(ws, row.actor, row.shared, row.candidate, spaces, **options)
            for row in test
        ]


def _paired(deltas, actors):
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


def compare(train, test, *, personal=False):
    """Use the same held-out examples for all methods, including ablations."""
    spaces = signals.support(train)
    labels = [row.label for row in test]
    actors = [row.actor for row in test]
    rate = sum(row.label for row in train) / len(train)
    full = _predict(train, test, spaces, personal=personal)

    def loss(probs):
        p = np.asarray(probs)
        return -np.log(np.maximum(1e-15, np.where(labels, p, 1 - p)))

    reference = loss(full)

    def report(probs):
        return {
            **prediction(labels, probs),
            **_paired(loss(probs) - reference, actors),
        }

    shuffled = [row.label for row in train]
    random.Random(31).shuffle(shuffled)
    control = [replace(r, label=y) for r, y in zip(train, shuffled, strict=True)]
    models = {
        "signals": prediction(labels, full),
        "rate": report([rate] * len(test)),
        "prior": report(_predict(train, test, spaces, prior_only=True)),
        ("pooled" if personal else "personal"): report(
            _predict(train, test, spaces, personal=not personal)
        ),
        "shuffled": report(_predict(control, test, spaces, personal=personal)),
    }
    # Bound repeated full fits on ledgers with many historical spaces.
    without = {}
    test_counts = signals.support(test)
    for space, count in Counter(spaces).most_common(8):
        reduced = _predict(train, test, spaces.keys() - {space}, personal=personal)
        without[space] = {
            "train_present": count,
            "test_present": test_counts.get(space, 0),
            "log_loss": float(loss(reduced).mean()),
            **_paired(loss(reduced) - reference, actors),
        }
    return {
        "models": models,
        "without_space": without,
        "spaces_omitted": len(spaces) - len(without),
    }


def evaluate(db, scope, train_end, as_of, *, mode="signals"):
    if not -float("inf") < train_end < as_of < float("inf"):
        raise ValueError("train-end must be finite and precede as-of")
    early, first = bandit._rewards(db, scope, train_end)
    train, training = signals.examples(early, training=True)
    del early
    later, last = bandit._rewards(db, scope, as_of, after=train_end)
    test, testing = signals.examples(later, training=False)
    spaces = signals.support(train)
    matched = [r for r in test if spaces.keys() & r.candidate["signals"].keys()]
    result = {
        "scope": scope,
        "mode": mode,
        "train_end": train_end,
        "as_of": as_of,
        "train_counts": first,
        "train_shortfalls": signals.shortfalls(training),
        "test_counts": last,
        "train": training,
        "test": testing,
        "test_unmatched": len(test) - len(matched),
        "test_actors_matched": len({r.actor for r in matched}),
        "status": "insufficient_data",
    }
    if not result["train_shortfalls"] and matched:
        result.update(
            status="evaluated", **compare(train, matched, personal=mode == "personal")
        )
    return result
