"""Content retrieval and full-slate VW selection. Inputs are already access-filtered."""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import tempfile
import threading
from collections import Counter
from functools import lru_cache
from itertools import islice
from pathlib import Path

import numpy as np

from . import feed, retrieval, signals, vectors

PRIOR_VERSION = "hybrid-v1"
FEATURE_VERSION = 2
EPSILON = 0.15
MAX_CANDIDATES = 64
VW_ARGS = (
    f"--ccb_explore_adf --epsilon {EPSILON} --quiet --random_seed 17 -b 16 -q sm -q sr"
)
_workspace_lock = threading.RLock()


def _stable_seed(value):
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:8], "little")


def _feature(name, value):
    data = json.dumps([name, value], ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.blake2s(data, digest_size=8).hexdigest()


def _unit_rows(values):
    rows = np.asarray(values, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[0] == 0:
        raise ValueError("Expected at least one vector per document")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Vectors must be finite and nonzero")
    return rows / norms


def _context_score(metadata, context, matches):
    score = 0.0
    for key, rule in matches.items():
        label = context.get(key)
        tags = metadata.get(rule["document_field"])
        if isinstance(label, str) and (
            label == tags or isinstance(tags, list) and label in tags
        ):
            score += rule["boost"]
    return score


def _metadata_features(metadata):
    # Short categorical attributes only. Free text, IDs and arrays of vectors are
    # inappropriate shared-policy features; the host supplies content vectors.
    result = []
    for key in sorted(metadata):
        value = metadata[key]
        for tag in value if isinstance(value, list) else [value]:
            if isinstance(tag, str) and len(tag) <= 64:
                result.append(_feature(key, tag))
    return sorted(set(result))[:24]


def _pool(
    documents,
    interests,
    context,
    matches,
    limit,
    rng,
    selection: feed.Selection,
    indexes,
    stats,
    adaptive_refs=None,
    scorer=None,
):
    """Score authorized documents, then keep a bounded, fillable shortlist."""
    options, control = selection.options, selection.control
    if not documents or control == "no_feed":
        return [], []
    adjust = np.zeros(len(documents))
    if matches:
        adjust += [_context_score(d["metadata"], context, matches) for d in documents]
    budget = min(len(documents), max(MAX_CANDIDATES, limit))
    order = rng.permutation(len(documents))
    if not control and options.prefer_unseen and selection.seen:
        for i, d in enumerate(documents):
            seen = selection.seen.get(d["id"])
            if seen and selection.now - seen[1] <= options.recent_seconds:
                adjust[i] -= 0.35

    def novel_item(i):
        if selection.known(documents[i]["id"]):
            return False
        matched, best = feed.interest_match(documents[i], selection)
        return not matched and best is not None

    def shortlist(order, scores):
        order = order[np.argsort(-scores[order], kind="stable")]
        if not control and len(order) > budget:
            # Reserve one representative per group before repeats can crowd
            # out a rare topic. Ties inherit the request's random order.
            if options.prefer_unseen and (
                selection.seen or selection.interacted or selection.seeds
            ):
                order = sorted(order, key=lambda i: selection.known(documents[i]["id"]))
            # Reserve at least one top candidate per active positive interest
            # before a single dense cluster family crowds out secondary hobbies.
            interest_reps = []
            if len(selection.interests) > 1:
                for g, (_, vec) in selection.interests.items():
                    hit = next(
                        (
                            i
                            for i in order
                            if selection.groups[documents[i]["id"]] == g
                            or (
                                (
                                    s := vectors.similarity(
                                        documents[i]["center"],
                                        vec,
                                        options.space_weights,
                                    )
                                )
                                is not None
                                and s >= options.interest_similarity
                            )
                        ),
                        None,
                    )
                    if hit is None:
                        best_i, best_s = None, 0.0
                        for i in order:
                            s = vectors.similarity(
                                documents[i]["center"], vec, options.space_weights
                            )
                            if s is not None and s > best_s:
                                best_i, best_s = i, s
                        hit = best_i
                    if hit is not None:
                        interest_reps.append(hit)
            # Keep the highest-ranked new alternatives before taking one
            # representative per group. Either preference can run out.
            novel = (i for i in order if novel_item(i))
            reserved = interest_reps + list(islice(novel, selection.discovery_count(limit)))
            if options.diverse:
                leaders = {}
                for i in [*reserved, *order]:
                    leaders.setdefault(selection.groups[documents[i]["id"]], i)
                    if len(leaders) == limit:
                        break
                reserved = list(leaders.values()) + reserved
            order = list(dict.fromkeys([*reserved, *order]))
        return order[:budget]

    predictions = {}
    if control in ("popular", "recent", "random"):
        if control != "random":
            field = "popularity" if control == "popular" else "published"
            order = sorted(order, key=lambda i: -(documents[i].get(field) or 0))
        indices = order[:budget]
        scores, signals = adjust, {}
    else:
        scores, candidates, signals = retrieval.rank_scores(
            documents, interests, indexes, options, budget, order, adjust, shortlist
        )
        indices = shortlist(candidates, scores)
        stats["rerank_pool"] = len(candidates)
        if scorer is not None:
            original = set(indices)
            merged = retrieval.expand(
                documents,
                adaptive_refs,
                indexes,
                options,
                budget,
                order,
                adjust,
                shortlist,
                indices,
                signals,
            )
            inputs = retrieval.evidence(merged, signals)
            cards = [{"signals": inputs[i]} for i in merged]
            utility = np.zeros(len(documents))
            utility[merged] = scorer(cards)
            predictions = {
                i: card["objective_probability"]
                for i, card in zip(merged, cards, strict=True)
                if "objective_probability" in card
            }
            if predictions:
                # Preserve dense priors (including adjustments) as tie breakers.
                ordered = merged[np.argsort(-scores[merged], kind="stable")]
                indices = shortlist(ordered, utility)
            stats["merged_pool"] = len(merged)
            stats["retrieved_by_model"] = len(set(indices) - original)
        stats["scored"] = {name: len(sig.indices) for name, sig in signals.items()}
        stats["reference_count"] = max((len(v) for v in interests.values()), default=0)
    evidence = retrieval.evidence(indices, signals)
    docs = [documents[i] for i in indices]
    pool = [
        {
            "source": control or "prior",
            "document_id": d["id"],
            "document_revision": d["revision"],
            "prior": float(scores[i]),
            "signals": evidence[i],
            **({"objective_probability": predictions[i]} if i in predictions else {}),
            "features": _metadata_features(d["metadata"]),
        }
        for i, d in zip(indices, docs, strict=True)
    ]
    return pool, docs


def _retrieval_features(c):
    # Log inputs, then derive the same bounded feature namespace at serve/train time.
    result = []
    for space, signal in c.get("signals", {}).items():
        prefix = _feature("space", space)
        result.extend(
            [
                prefix,
                _feature("source", signal["kind"]),
                f"{prefix}_sim:{signal['similarity']:.8g}",
                f"{prefix}_pos:{signal['positive']:.8g}",
                f"{prefix}_neg:{signal['negative']:.8g}",
            ]
        )
    if c.get("exposures"):
        result.append(f"seen:{min(1, c['exposures'] / 10):.8g}")
    if c.get("interests"):
        result.append(f"coverage:{min(1, len(c['interests']) / 10):.8g}")
    return sorted(set(result))


def _feature_lines(candidates, shared, version=FEATURE_VERSION):
    lines = ["ccb shared |s " + " ".join(shared)]
    for candidate in candidates:
        lines.append(
            f"ccb action |a prior:{candidate['prior']:.8g} |m "
            + " ".join(candidate["features"])
            + (
                " |r " + " ".join(_retrieval_features(candidate))
                if version >= 2
                else ""
            )
        )
    return lines


def _epsilon_draw(pool, mask, rng, scores=None):
    """Sample within the slot mask, resolving equal utilities with the content prior."""
    best = max(
        mask, key=lambda i: (scores[i] if scores is not None else 0, pool[i]["prior"])
    )
    choice = int(rng.choice(mask)) if rng.random() < EPSILON else best
    p = EPSILON / len(mask)
    top = 1 - EPSILON + p
    entropy = -top * math.log2(top) - (len(mask) - 1) * p * math.log2(p)
    return choice, top if choice == best else p, entropy


def _save(workspace):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "policy.vw")
        workspace.save(str(path))
        return path.read_bytes()


@lru_cache(maxsize=4)
def _serving_workspace(model: bytes):
    from vowpalwabbit import Workspace

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "policy.vw")
        path.write_bytes(model)
        return Workspace(arg_list=["--quiet", "-i", str(path)])


# Drop cached VW objects before Python tears down the native extension.
atexit.register(_serving_workspace.cache_clear)


def rank(
    documents,
    interests,
    seeds,
    context,
    matches,
    limit,
    seed,
    model=None,
    *,
    decision: feed.Selection | None = None,
    past=(),
    indexes=None,
    feature_version=FEATURE_VERSION,
    signal_model=None,
    actor=None,
    adaptive_refs=None,
):
    """Return the sampled ordering and its decision-time training record."""
    if decision is None:
        # Array-only entry point for small local dense evaluations.
        documents = sorted((dict(d) for d in documents), key=lambda d: d["id"])
        references = [(v, w) for v, w in interests if w and np.linalg.norm(v) > 1e-12]
        for d in documents:
            block = vectors.Block("dense", list(_unit_rows(d["vectors"])))
            d["blocks"] = {"dense": block}
            d["center"] = {"dense": vectors.center(block)}
            if d["id"] in seeds:
                references.append((d["center"]["dense"], 1.0))
        interests = (
            {
                "dense": [
                    (v, w)
                    for v, (_, w) in zip(
                        _unit_rows([r for r, _ in references]), references, strict=True
                    )
                ]
            }
            if references
            else {}
        )
        decision = feed.Selection(
            feed.clusters(documents, feed.Settings()), seeds=set(seeds)
        )
    options, control = decision.options, decision.control
    request_seed = _stable_seed(seed)
    rng = np.random.default_rng(request_seed)
    stats = {}
    shared = sorted(
        _feature(k, v)
        for k, v in context.items()
        if k in matches and isinstance(v, str)
    )

    def predict(cards):
        if (
            not signal_model
            or signal_model["schema"] not in signals.SCHEMAS
            or not model
            or actor is None
        ):
            raise ValueError("Invalid VW signal model")
        with _workspace_lock:
            return signals.score_pool(
                _serving_workspace(model), signal_model, actor, shared, cards
            )

    pool, shortlist = _pool(
        documents,
        {} if control == "context" else interests,
        context,
        matches,
        limit,
        rng,
        decision,
        indexes,
        stats,
        adaptive_refs,
        predict if adaptive_refs is not None else None,
    )
    feed.annotate(pool, shortlist, decision, past)
    audit = {
        "feature_version": feature_version,
        "retrieval": stats,
        "model_version": hashlib.sha256(model).hexdigest() if model else PRIOR_VERSION,
        "seed": str(request_seed),
        "candidates": pool,
        "shared": shared,
        "slots": [],
    }
    items = []
    if not pool or limit <= 0:
        return items, audit
    scores = None
    lines = []
    if signal_model and (not control or control == "unconstrained"):
        if adaptive_refs is None:
            scores = predict(pool)
        else:
            rate = signal_model["base_rate"]
            scores = [
                signal_model["weight"] * (c.get("objective_probability", rate) - rate)
                for c in pool
            ]
        audit["signal_model"] = signal_model["schema"]
    elif model and not signal_model:
        lines = _feature_lines(pool, shared, feature_version)
    size = min(limit, len(pool))
    if not control and options.strict:
        size = min(size, len({c["cluster"] for c in pool}))
    remaining = set(range(len(pool)))
    used = Counter()
    previous = None
    pair_scores = feed.pair_scores(shortlist, options)
    similarities = np.full(len(pool), -np.inf)
    wanted = decision.discovery_count(size)
    has_familiar = any(c.get("interests") for c in pool)
    for pos in range(size):
        if control:
            mask, intent = sorted(remaining), "control"
        else:
            mask, intent = feed.choose_mask(
                pool,
                remaining,
                used,
                previous,
                size - pos,
                wanted,
                decision,
                similarities,
                scores=scores,
                has_familiar=has_familiar,
            )
        slot_scores = scores
        if intent == "discovery" and not control:
            base_u = scores if scores is not None else [c["prior"] for c in pool]
            slot_scores = [
                base_u[i]
                - (
                    0.20 * max(0.0, float(similarities[i]))
                    if np.isfinite(similarities[i])
                    else 0.0
                )
                for i in range(len(pool))
            ]
        if control and control != "unconstrained":
            action = mask[0]  # Control pools already have their requested order.
            probability = 1.0
            entropy = 0.0
            mask = [action]
        elif not model or scores is not None:
            action, probability, entropy = _epsilon_draw(pool, mask, rng, slot_scores)
        else:
            # VW conditions on the actual preceding choices. Constrain those
            # slots to their logged actions, then draw once from this mask.
            slot = f"ccb slot {','.join(map(str, mask))} 'seed={request_seed}-{pos} |"
            with _workspace_lock:
                distribution = _serving_workspace(model).predict(
                    "\n".join([*lines, slot])
                )[-1]
            action, probability = distribution[0]
            probs = np.array([p for _, p in distribution if p > 0])
            entropy = float(-(probs * np.log2(probs)).sum())
            lines.append(f"ccb slot {action} |")
        if action not in mask or not 0 < probability <= 1:
            raise RuntimeError("Invalid conditional draw")
        chosen = pool[action]
        if intent == "discovery":
            wanted -= 1
        similarities = np.maximum(similarities, pair_scores(action))
        previous = chosen["cluster"]
        used[previous] += 1
        remaining.remove(action)
        items.append({k: chosen[k] for k in ("document_id", "document_revision")})
        audit["slots"].append(
            {
                "document_id": chosen["document_id"],
                "action_index": int(action),
                "probability": float(probability),
                "entropy_bits": max(0.0, entropy),
                "intent": intent,
                "support": hex(sum(1 << i for i in mask)),
            }
        )
    feed.record_distances(
        audit["slots"], [shortlist[s["action_index"]] for s in audit["slots"]], options
    )
    # Retain all decision-time inputs to the versioned VW serializer.
    for i in remaining:
        candidate = pool[i]
        pool[i] = {
            k: candidate[k]
            for k in (
                "document_id",
                "document_revision",
                "cluster",
                "prior",
                "features",
                "source",
            )
        }
        if "objective_probability" in candidate:
            pool[i]["objective_probability"] = candidate["objective_probability"]
        for key in ("signals", "exposures", "interests"):
            if candidate[key]:
                pool[i][key] = candidate[key]
    return items, audit


def _train_record(ws, record):
    audit = record["audit"]
    lines = _feature_lines(
        audit["candidates"], audit["shared"], audit.get("feature_version", 1)
    )
    for choice, reward in zip(audit["slots"], record["rewards"], strict=True):
        action = choice["action_index"]
        if reward is None:
            # Preserve the actual prefix for later slot updates. Constraining an
            # unlabeled slot to its recorded action supplies no reward.
            lines.append(f"ccb slot {action} |")
        else:
            cost = (1.0 - reward) / 2
            support = choice.get("support")
            mask = ""
            if support:
                bits = int(support, 16)
                mask = " " + ",".join(
                    str(i) for i in range(len(audit["candidates"])) if bits & (1 << i)
                )
            lines.append(
                f"ccb slot {action}:{cost:.8g}:{choice['probability']:.10g}{mask} |"
            )
    ws.learn("\n".join(lines))


def train_policy(records):
    """Rebuild from corrected feedback, limiting how much any one actor contributes."""
    import random

    counts = {}
    retained = []
    for record in reversed(records):
        actor = record["actor"]
        if counts.get(actor, 0) < 20:
            retained.append(record)
            counts[actor] = counts.get(actor, 0) + 1
    if len(retained) < 20 or len(counts) < 10:
        return None
    if len({r for row in retained for r in row["rewards"] if r is not None}) < 2:
        return None
    from vowpalwabbit import Workspace

    passes = 3 if len(retained) < 200 else 2
    l2 = 0.02 / max(100, len(retained) * passes)
    workspace = Workspace(f"{VW_ARGS} --l2 {l2:.8g}")
    try:
        ordered = list(reversed(retained))
        rng = random.Random(17)
        for ep in range(passes):
            batch = list(ordered)
            if ep > 0:
                rng.shuffle(batch)
            for record in batch:
                _train_record(workspace, record)
        return _save(workspace)
    finally:
        workspace.finish()
