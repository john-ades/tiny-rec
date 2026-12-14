"""Supervised VW action prediction on displayed cards with closed outcome windows."""

from __future__ import annotations

import math
import random
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass

from .store import digest

SCHEMA = "signals-v1"


@dataclass(frozen=True)
class Example:
    actor: str
    shared: list[str]
    candidate: dict
    label: int


def examples(records, *, training):
    """Keep decision chronology. A very active actor cannot crowd out other readers."""
    rows = []
    decisions = Counter()
    missing = 0
    for record in reversed(records):
        actor = record["actor"]
        if training and decisions[actor] >= 20:
            continue
        audit = record["audit"]
        observed = []
        for slot, reward in zip(audit["slots"], record["rewards"], strict=True):
            if reward is None:
                continue
            card = audit["candidates"][slot["action_index"]]
            if card["document_id"] != slot["document_id"]:
                raise ValueError("Stored action disagrees with the recorded card")
            if not card.get("signals"):
                missing += 1
                continue
            observed.append(Example(actor, audit["shared"], card, int(reward != 0)))
        if observed:
            decisions[actor] += 1
            rows.extend(reversed(observed))
    rows.reverse()
    return rows, {
        "decisions": sum(decisions.values()),
        "actors": len(decisions),
        "examples": len(rows),
        "actions": sum(row.label for row in rows),
        "missing_signals": missing,
    }


def shortfalls(counts):
    """Report what is still missing after filtering, without creating a version."""
    observed = {**counts, "non_actions": counts["examples"] - counts["actions"]}
    minimum = {"decisions": 20, "actors": 10, "actions": 5, "non_actions": 5}
    return {k: n - observed[k] for k, n in minimum.items() if observed[k] < n}


def features(actor, shared, card, spaces, *, personal=False, prior_only=False):
    """Identical serializer for historical and current decision-time inputs."""
    if prior_only:
        return f"|p prior:{card['prior']:.8g}"
    general, reader = [], []
    for space, signal in sorted(card.get("signals", {}).items()):
        if space not in spaces:
            continue
        name = digest(["space", space])[:16]
        general.append(name)
        # Only slopes vary by reader. Never send raw host strings to VW.
        cross = digest(["actor-space", actor, space])[:16] if personal else None
        for key in ("similarity", "positive", "negative"):
            value = signal[key]
            if value:
                general.append(f"{name}_{key}:{value:.8g}")
                if cross:
                    reader.append(f"{cross}_{key}:{value:.8g}")
    return f"|s {' '.join(shared)} |r {' '.join(general)} |u {' '.join(reader)}"


@contextmanager
def fit(rows, spaces, *, personal=False, prior_only=False):
    from vowpalwabbit import Workspace

    ws = Workspace(
        "--quiet --loss_function logistic --link logistic -b 20 -q sr --random_seed 17"
    )
    try:
        # Break position and actor runs without changing the time split.
        order = list(rows)
        random.Random(17).shuffle(order)
        for row in order:
            line = features(
                row.actor,
                row.shared,
                row.candidate,
                spaces,
                personal=personal,
                prior_only=prior_only,
            )
            ws.learn(f"{2 * row.label - 1} {line}")
        yield ws
    finally:
        ws.finish()


def predict(ws, actor, shared, card, spaces, **options):
    p = float(ws.predict(features(actor, shared, card, spaces, **options)))
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Invalid VW action probability")
    return p


def score_pool(ws, model, actor, shared, pool):
    """Keep the original prior intact. Unsupported items get neutral utility."""
    scores = []
    spaces = model["spaces"]
    for card in pool:
        if spaces.keys().isdisjoint(card["signals"]):
            scores.append(0.0)
            continue
        p = predict(ws, actor, shared, card, spaces, personal=model["personal"])
        card["objective_probability"] = p
        scores.append(model["weight"] * (p - model["base_rate"]))
    return scores


def support(rows):
    return dict(
        sorted(
            Counter(space for row in rows for space in row.candidate["signals"]).items()
        )
    )
