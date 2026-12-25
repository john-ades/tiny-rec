"""Supervised VW action prediction on displayed cards with closed outcome windows."""

from __future__ import annotations

import math
import random
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass

from .store import digest

SCHEMA = "signals-v1"
SCHEMAS = frozenset({"signals-v1", "signals-v2"})
SERIALIZER = 2
PERSONAL_SCALE = 0.22


@dataclass(frozen=True)
class Example:
    actor: str
    shared: list[str]
    candidate: dict
    label: int
    position: int = 0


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
        for pos, (slot, reward) in enumerate(
            zip(audit["slots"], record["rewards"], strict=True)
        ):
            if reward is None:
                continue
            card = audit["candidates"][slot["action_index"]]
            if card["document_id"] != slot["document_id"]:
                raise ValueError("Stored action disagrees with the recorded card")
            if not card.get("signals"):
                missing += 1
                continue
            observed.append(
                Example(actor, audit["shared"], card, int(reward != 0), pos)
            )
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


def features(
    actor,
    shared,
    card,
    spaces,
    *,
    personal=False,
    prior_only=False,
    names=None,
    serializer=SERIALIZER,
    position=0,
):
    """Identical serializer for historical and current decision-time inputs."""
    if prior_only:
        return f"|p prior:{card['prior']:.8g}"
    v2 = serializer >= 2
    general, reader = [], []
    sims, nets = [], []
    p_scale = PERSONAL_SCALE if v2 else 1.0
    for space, signal in sorted(card.get("signals", {}).items()):
        if space not in spaces:
            continue
        # This cache lives for a single pool, never across readers.
        if names is not None and space in names:
            name, cross = names[space]
        else:
            name = digest(["space", space])[:16]
            cross = digest(["actor-space", actor, space])[:16] if personal else None
            if names is not None:
                names[space] = (name, cross)
        general.append(name)
        if v2:
            sims.append(float(signal.get("similarity", 0.0)))
            nets.append(
                float(signal.get("positive", 0.0)) + float(signal.get("negative", 0.0))
            )
        for key in ("similarity", "positive", "negative"):
            value = signal[key]
            if value:
                general.append(f"{name}_{key}:{value:.8g}")
                if cross:
                    reader.append(f"{cross}_{key}:{p_scale * value:.8g}")
    if v2 and sims:
        prior = card.get("prior")
        if prior is not None and prior:
            general.append(f"prior:{prior:.8g}")
        if len(sims) >= 2:
            mn, mx = min(sims), max(sims)
            general.append(f"min_sim:{mn:.8g}")
            general.append(f"spread:{mx - mn:.8g}")
            general.append(f"min_net:{min(nets):.8g}")
        if spaces:
            general.append(f"cov:{len(sims) / len(spaces):.8g}")
    pos_ns = ""
    if v2 and position > 0:
        # Linear-PAL position confounder during training; slot 0 is the serve-time reference.
        pos_ns = f" |b log_pos:{math.log1p(position):.6g} slot_{min(position, 8)}"
    return f"|s {' '.join(shared)} |r {' '.join(general)} |u {' '.join(reader)}{pos_ns}"


@contextmanager
def fit(rows, spaces, *, personal=False, prior_only=False):
    from vowpalwabbit import Workspace

    passes = 1 if not rows else (6 if len(rows) < 500 else 4)
    total_steps = max(100, len(rows) * passes)
    l2 = 0.02 / total_steps
    interactions = "" if prior_only else " -q sr"
    ws = Workspace(
        f"--quiet --loss_function logistic --link logistic -b 20{interactions} --l2 {l2:.8g} --random_seed 17"
    )
    try:
        # Multi-pass deterministic shuffles converge small samples and remove label-order drift.
        rng = random.Random(17)
        for _ in range(passes):
            order = list(rows)
            rng.shuffle(order)
            for row in order:
                line = features(
                    row.actor,
                    row.shared,
                    row.candidate,
                    spaces,
                    personal=personal,
                    prior_only=prior_only,
                    position=row.position,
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
    names = {}
    spaces = model["spaces"]
    serializer = model.get("serializer", 1)
    for card in pool:
        if spaces.keys().isdisjoint(card["signals"]):
            scores.append(0.0)
            continue
        p = predict(
            ws,
            actor,
            shared,
            card,
            spaces,
            personal=model["personal"],
            names=names,
            serializer=serializer,
        )
        card["objective_probability"] = p
        scores.append(model["weight"] * (p - model["base_rate"]))
    return scores


def support(rows):
    return dict(
        sorted(
            Counter(space for row in rows for space in row.candidate["signals"]).items()
        )
    )
