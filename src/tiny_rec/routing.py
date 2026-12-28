"""Resolve surface defaults once, before grouping, retrieval or sampling."""

from dataclasses import replace

import numpy as np

from . import retrieval
from .store import digest


def dense_default(db, app, surface, settings):
    if settings.get("space_weights"):
        return False
    if "dense_first" in settings:
        return settings["dense_first"]
    return settings.get("adaptive") or bool(
        db.execute(
            "SELECT 1 FROM dense_defaults WHERE app=? AND surface=?", (app, surface)
        ).fetchone()
    )


def register(db, app, surface, policy, *, new):
    if new:
        db.execute("INSERT INTO dense_defaults VALUES (?,?)", (app, surface))
    settings = policy.get("feed", {})
    goal = policy.get("objective")
    if (
        goal
        and policy["actions"][goal["action"]]["weight"]
        and "experiment" not in policy
        and dense_default(db, app, surface, settings)
        and settings.get("adaptive", dense_default(db, app, surface, {}))
    ):
        db.execute(
            "INSERT INTO adaptive_state(app,surface,policy_revision) VALUES (?,?,?)",
            (app, surface, policy["revision"]),
        )


def resolve(db, app, surface, settings, options, refs, docs, spaces):
    if options.space_weights:
        return options, "weighted"
    if not dense_default(db, app, surface, settings):
        return options, "blend"
    # Compare IDs only after authorization. A measured zero is still evidence.
    dense = {s: 1.0 for s, (kind, _) in spaces.items() if kind == "dense"}
    if hasattr(docs, "present_spaces"):
        if not refs:
            return options, "cold"
        present = docs.present_spaces(dense)
        if present.isdisjoint(refs):
            return options, "fallback"
        if len(dense) != len(spaces):
            options = replace(
                options, space_weights={s: 1.0 for s in dense if s in present}
            )
        return options, "dense"
    if not any(s in dense and any(s in d["blocks"] for d in docs) for s in refs):
        return options, "fallback" if refs else "cold"
    # All-dense catalogs can use the fast unchanged path.
    if len(dense) != len(spaces):
        usable = {s: 1.0 for d in docs for s in d["blocks"] if s in dense}
        options = replace(options, space_weights=usable)
    return options, "dense"


def shadow(audit, catalog, refs, indexes, seed):
    """Measure alternative signals after the draw, without changing serving evidence."""
    slots = audit["slots"]
    if len(slots) > 64:
        slots = sorted(slots, key=lambda slot: digest([seed, slot["document_id"]]))[:64]
    cards = [audit["candidates"][s["action_index"]] for s in slots]
    docs = [catalog[c["document_id"]] for c in cards]
    measured = {}
    for space, queries in sorted(refs.items()):
        indices = [
            i
            for i, d in enumerate(docs)
            if space in d["blocks"] and space not in cards[i]["signals"]
        ]
        if indices:
            measured[space] = retrieval.score(docs, indices, space, queries, indexes)
    for i, signals in retrieval.evidence(np.arange(len(cards)), measured).items():
        if signals:
            cards[i]["shadow_signals"] = signals
