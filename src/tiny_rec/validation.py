"""Fit frozen VW challengers and screen them on strictly later, covered displays."""

import json
import random
from collections import Counter
from dataclasses import replace

import numpy as np

from . import bandit, ranking, rollout, signals
from .comparison import paired


def records(db, scope, now):
    # These are freshly decoded copies. Never modify the serving snapshot or
    # feed shadow features to the original conditional bandit.
    raw, counts = bandit._rewards(db, scope, now)
    usable = []
    for record in raw:
        audit = record["audit"]
        if audit["feed"].get("strategy") != "dense":
            continue
        measured = False
        for slot, label in zip(audit["slots"], record["rewards"], strict=True):
            if label is not None:
                card = audit["candidates"][slot["action_index"]]
                card["signals"].update(card.get("shadow_signals", {}))
                measured |= bool(card["signals"])
        if measured:
            usable.append(record)
    return usable, counts


def enough(counts):
    return (
        counts["decisions"] >= 100
        and counts["actors"] >= 20
        and counts["actions"] >= 10
        and counts["examples"] - counts["actions"] >= 10
    )


def predict(train, test, spaces, *, save=False, **options):
    with signals.fit(train, spaces, **options) as ws:
        p = np.array(
            [
                signals.predict(ws, r.actor, r.shared, r.candidate, spaces, **options)
                for r in test
            ]
        )
        return p, ranking._save(ws) if save else None


def incumbent(db, scope, version, test):
    model = rollout.load(db, scope, version)
    meta = json.loads(model["diagnostics"])
    if not meta.get("automatic"):
        raise ValueError("Cannot automatically replace a manual ranker")
    spec = meta["signals"]
    use = {r.actor for r in test}
    default = np.full(len(test), spec["base_rate"])
    if spec["personal"]:
        use = {
            r[0]
            for r in db.execute(
                f"SELECT actor FROM personal_readers WHERE {rollout.WHERE} AND version=?",
                (*scope, version),
            )
        }
        default = incumbent(db, scope, meta["shared_version"], test)
    with ranking._workspace_lock:
        ws = ranking._serving_workspace(model["model"])
        serializer = spec.get("serializer", 1)
        for i, r in enumerate(test):
            if r.actor in use and spec["spaces"].keys() & r.candidate["signals"].keys():
                default[i] = signals.predict(
                    ws,
                    r.actor,
                    r.shared,
                    r.candidate,
                    spec["spaces"],
                    personal=spec["personal"],
                    serializer=serializer,
                )
    return default


def screen(db, scope, train, test, weight, parent, *, personal=False, admitted=None):
    labels = np.array([r.label for r in test])
    actors = [r.actor for r in test]

    def loss(p):
        return -np.log(np.maximum(1e-15, np.where(labels, p, 1 - p)))

    def compare(base, candidate):
        return paired(loss(base) - loss(candidate), actors)

    def wins(delta):
        ci = delta["actor_bootstrap_95"]
        return ci is not None and ci[0] > 0

    support = signals.support(train)
    dense = {
        s
        for row in train
        for s, v in row.candidate["signals"].items()
        if v["kind"] == "dense"
    }
    # Bound ablations and require evidence from both sides of the split.
    report: dict = {"mode": "personal" if personal else "signals", "without_space": {}}
    if admitted is None:
        extras = sorted(support.keys() - dense, key=lambda s: (-support[s], s))[:8]
        selected = set(dense)
        if extras:
            full = dense.union(extras)
            p, _ = predict(train, test, full)
            for s in extras:
                reduced, _ = predict(train, test, full - {s})
                delta = compare(reduced, p)
                observed = sum(s in r.candidate["signals"] for r in test)
                report["without_space"][s] = {**delta, "observed": observed}
                if observed >= 10 and wins(delta):
                    selected.add(s)
    else:
        selected = set(admitted) & support.keys()
    if not selected:
        return report, None
    spaces = {s: support[s] for s in sorted(selected)}
    candidate, blob = predict(train, test, spaces, save=True, personal=personal)
    baseline, _ = predict(train, test, spaces, prior_only=True)
    current = incumbent(db, scope, parent, test) if parent else baseline
    if personal:
        # A stale shared incumbent alone is too easy to beat.
        pooled, _ = predict(train, test, spaces)
        report["vs_shared"] = compare(pooled, candidate)
        if not wins(report["vs_shared"]):
            return report, None
    shuffled = [r.label for r in train]
    random.Random(31).shuffle(shuffled)
    control = [replace(r, label=y) for r, y in zip(train, shuffled, strict=True)]
    wrong, _ = predict(control, test, spaces, personal=personal)
    delta = compare(current, candidate)
    rate = sum(r.label for r in train) / len(train)
    report.update(
        spaces=spaces,
        log_loss=float(loss(candidate).mean()),
        incumbent=delta,
        dense=compare(baseline, candidate),
        training_rate=compare(np.full(len(test), rate), candidate),
        shuffled=compare(wrong, candidate),
        brier_delta=float(np.mean((candidate - labels) ** 2 - (current - labels) ** 2)),
    )
    known = {r.actor for r in train}
    report["cohorts"] = {}
    for name, returning in (("returning", True), ("new", False)):
        group = np.array([(a in known) == returning for a in actors])
        if group.sum() >= 10:
            report["cohorts"][name] = float(
                (loss(current) - loss(candidate))[group].mean()
            )
    if (
        not wins(delta)
        or report["training_rate"]["loss_minus_signals"] <= 0
        or report["dense"]["loss_minus_signals"] <= 0
        or report["shuffled"]["loss_minus_signals"] <= 0
        or report["brier_delta"] > 0.01
        or any(v < -0.01 for v in report["cohorts"].values())
    ):
        return report, None
    spec = {
        "personal": personal,
        "schema": signals.SCHEMA,
        "serializer": signals.SERIALIZER,
        "weight": weight,
        "spaces": spaces,
        "base_rate": rate,
    }
    return report, (blob, spec)


def evaluate(db, scope, policy, history, parent, report, last_fit):
    if len(history) < 120:
        return None
    # Split on whole timestamps. Rebuild training labels as known then, so
    # corrections and still-open windows cannot leak across the cutoff.
    first = history[-max(100, len(history) // 4)]["created"]
    cut = float(np.nextafter(float(first), -np.inf))
    if last_fit is not None:
        cut = max(cut, last_fit)
    early, _ = records(db, scope, cut)
    later = [r for r in history if r["created"] > cut]
    train, training = signals.examples(early, training=True)
    test, counts = signals.examples(later, training=False)
    report.update(
        training=training,
        validation=counts,
        cutoff=cut,
        train_shortfalls=signals.shortfalls(training),
    )
    if signals.shortfalls(training) or not enough(counts):
        return None
    weight = policy["actions"][policy["objective"]["action"]]["weight"]
    report["stage"] = "kept_incumbent"
    if parent:
        active = json.loads(rollout.load(db, scope, parent)["diagnostics"])
        counts_by_actor = Counter(r["actor"] for r in early)
        returning = {a for a, n in counts_by_actor.items() if n >= 10}
        sample, qualified = signals.examples(
            [r for r in later if r["actor"] in returning], training=False
        )
        report["personal_validation"] = qualified
        if enough(qualified) and active.get("automatic"):
            shared_version = active["shared_version"]
            shared = json.loads(rollout.load(db, scope, shared_version)["diagnostics"])
            details, result = screen(
                db,
                scope,
                train,
                sample,
                weight,
                parent,
                personal=True,
                admitted=shared["signals"]["spaces"],
            )
            report["personal"] = details
            if result:
                report["shared_version"] = shared_version
                return *result, returning
    details, result = screen(db, scope, train, test, weight, parent)
    report["shared"] = details
    if result:
        return *result, set()
    return None
