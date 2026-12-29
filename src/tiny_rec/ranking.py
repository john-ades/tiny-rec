"""Content retrieval and full-slate VW selection. Inputs are already access-filtered."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import threading
import weakref
from collections import Counter, OrderedDict
from contextlib import suppress
from itertools import chain, islice
from pathlib import Path

import numpy as np

from . import feed, retrieval, signals, vectors
from .retrieval import _top_k_stable

PRIOR_VERSION = "hybrid-v1"
FEATURE_VERSION = 2
EPSILON = 0.15
MAX_CANDIDATES = 64
VW_ARGS = (
    f"--ccb_explore_adf --epsilon {EPSILON} --quiet --random_seed 17 -b 16 -q sm -q sr"
)
_tls = threading.local()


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


def _priority_top(order, scores, known, count):
    """Take a stable score prefix with optional unseen-first priority."""
    if known is None:
        return _top_k_stable(order, scores[order], count)
    mask = known[order]
    unseen = order[~mask]
    first = _top_k_stable(unseen, scores[unseen], count)
    if len(first) == count:
        return first
    seen = order[mask]
    return np.concatenate(
        (first, _top_k_stable(seen, scores[seen], count - len(first)))
    )


def _group_codes(documents, groups, order):
    if isinstance(groups, feed.InventoryGroups) and groups.aligned(documents):
        return groups.codes_for(order), groups.code_count
    # Standalone callers can supply arbitrary labels independent of metadata.
    vocab = {}
    codes = np.fromiter(
        (vocab.setdefault(groups[d["id"]], len(vocab)) for d in documents),
        np.int32,
        len(documents),
    )
    return codes[order], len(vocab)


def _leaders(documents, groups, reserved, window, order, scores, known, limit):
    # Most requests find all their groups in this bounded prefix.
    first = {}
    for i in chain(reserved, window):
        first.setdefault(groups[documents[i]["id"]], i)
        if len(first) == limit:
            break
    if isinstance(groups, feed.InventoryGroups) and len(first) == groups.cluster_count:
        return list(first.values())
    if len(first) < limit and len(window) < len(order):
        labels, count = _group_codes(documents, groups, order)
        if len(first) < count:
            eligible = np.ones(len(order), dtype=bool)
            if known is not None:
                seen = known[order]
                has_unseen = np.zeros(count, dtype=bool)
                has_unseen[labels[~seen]] = True
                eligible &= ~(seen & has_unseen[labels])
            values = scores[order]
            best = np.full(count, -np.inf)
            np.maximum.at(best, labels[eligible], values[eligible])
            tied = np.flatnonzero(eligible & (values == best[labels]))
            # Preserve permutation order among equal-scoring group winners.
            winners = np.full(count, len(order))
            np.minimum.at(winners, labels[tied], tied)
            chosen = order[tied[winners[labels[tied]] == tied]]
            for i in _priority_top(chosen, scores, known, limit):
                first.setdefault(groups[documents[i]["id"]], i)
                if len(first) == limit:
                    break
    return list(first.values())


def _scalar_reservations(documents, selection, order, limit):
    """Reference path for standalone documents and non-dense interest vectors."""
    options = selection.options
    reserved = []
    if len(selection.interests) > 1:
        for group, (_, vector) in selection.interests.items():
            best, best_score = None, 0.0
            for i in order:
                doc = documents[i]
                if selection.groups[doc["id"]] == group:
                    best = i
                    break
                sim = vectors.similarity(doc["center"], vector, options.space_weights)
                if sim is not None and sim >= options.interest_similarity:
                    best = i
                    break
                if sim is not None and sim > best_score:
                    best, best_score = i, sim
            if best is not None:
                reserved.append(best)

    def novel():
        for i in order:
            doc = documents[i]
            if not selection.known(doc["id"]):
                matches, value = feed.interest_match(doc, selection)
                if not matches and value is not None:
                    yield i

    return reserved + list(islice(novel(), selection.discovery_count(limit)))


def _interest_spaces(documents, selection, interests):
    """Group interest columns by enabled space, retaining center iteration order."""
    indexes = documents._segment.indexes
    weights = selection.options.space_weights
    queries = []
    for name in sorted(indexes):
        if weights and name not in weights:
            continue
        cols, centers = [], []
        for j, (_, center) in enumerate(interests):
            if name in center:
                if (
                    indexes[name].kind != "dense"
                    or np.asarray(center[name]).dtype != np.float32
                ):
                    # Stacking mixed dtypes promotes every dot product. Preserve
                    # the caller's precision in the scalar path instead.
                    return None
                cols.append(j)
                centers.append(center[name])
        if cols:
            queries.append(
                (
                    indexes[name],
                    np.array(cols),
                    np.stack(centers),
                    weights[name] if weights else 1.0,
                )
            )
    return queries


def _center_groups(index, rows):
    if isinstance(index, retrieval.CompositeSpaceIndex):
        yield from index.groups(rows)
    elif index.doc_to_pos is None:
        yield index, np.arange(len(rows)), rows
    else:
        pos = index.doc_to_pos[rows]
        out = np.flatnonzero(pos >= 0)
        if len(out):
            yield index, out, pos[out]


def _affinities(documents, indices, queries, count, *, threshold=None):
    """Weighted center cosine for a bounded tile. NaN denotes no shared space."""
    rows = documents._rows[indices]
    if not len(rows):
        return np.empty((0, count))
    total = None
    mass = None
    for index, cols, queries_by_space, weight in queries:
        single = len(queries) == 1 and len(cols) == count and weight == 1
        for physical, out, pos in _center_groups(index, rows):
            m, width = len(pos), physical.centers.shape[1]
            if physical.center_inv_norms is not None:
                need = m * width
                cbuf = getattr(_tls, "center_buf", None)
                if cbuf is None or len(cbuf) < need:
                    cbuf = _tls.center_buf = np.empty(
                        max(need, (3 << 20) // 4), np.float32
                    )
                centers = cbuf[:need].reshape(m, width)
                np.copyto(centers, physical.centers[pos])
                centers *= physical.center_inv_norms[pos, None]
            else:
                centers = physical.centers[pos]
            if (
                threshold is not None
                and single
                and len(out) == len(rows)
                and m >= 64
                and width <= 65536
                and np.all(np.linalg.norm(queries_by_space, axis=1) <= 2)
            ):
                sims = centers @ queries_by_space.T
                # Bound the difference between 2D SGEMM and scalar 1D dot.
                # Re-evaluate any entry near the cutoff or fallback maximum
                # with the exact scalar vector @ vector kernel.
                error = 8 * width * np.finfo(np.float32).eps
                near = np.abs(sims - threshold) <= 2 * error
                col_max = sims.max(axis=0)
                below = col_max < threshold + 2 * error
                if below.any():
                    near[:, below] |= sims[:, below] >= col_max[below] - 2 * error
                if near.any():
                    rs, cs = np.nonzero(near)
                    for r, c in zip(rs.tolist(), cs.tolist(), strict=True):
                        sims[r, c] = centers[r] @ queries_by_space[c]
                return np.clip(sims.astype(np.float64), -1, 1)
            # Pairwise dot kernels preserve the scalar vector @ vector rounding
            # at the match threshold and for ties in the fallback maximum.
            sims = (centers[:, None, None, :] @ queries_by_space[None, :, :, None])[
                :, :, 0, 0
            ]
            if single and len(out) == len(rows):
                # Compare in double precision like float(v @ w) even if the
                # caller supplies a cutoff between two adjacent float32s.
                return np.clip(sims.astype(np.float64), -1, 1)
            if total is None:
                total = np.zeros((len(rows), count))
                mass = np.zeros_like(total)
            assert mass is not None
            keys = np.ix_(out, cols)
            total[keys] += weight * sims.astype(np.float64, copy=False)
            mass[keys] += weight
    if total is None:
        return np.full((len(rows), count), np.nan)
    assert mass is not None
    total[mass == 0] = np.nan
    np.divide(total, mass, out=total, where=mass > 0)
    return np.clip(total, -1, 1, out=total)


def _possible_reps(documents, order, query, threshold):
    """Screen ungrouped interests, then compare contenders with scalar rounding."""
    index, _, centers, _ = query
    count, width = centers.shape
    if (
        len(order) != len(documents)
        or count > 32
        or width > 65536
        or not np.all(np.linalg.norm(centers, axis=1) <= 2)
    ):
        return order
    # For normalized rows the absolute float32 dot error is bounded by
    # gamma(width) * ||x|| * ||y||. Allow for both reduction orders and
    # scaling the quantized row before vs after the dot. Keep every possible
    # threshold hit and every possible tie with each tile's maximum.
    error = 8 * width * np.finfo(np.float32).eps
    keep = np.zeros(len(documents), dtype=bool)
    for start in range(0, len(documents), retrieval.TILE):
        rows = documents._rows[start : start + retrieval.TILE]
        groups = tuple(_center_groups(index, rows))
        if sum(len(pos) for _, _, pos in groups) != len(rows):
            return order
        approx = retrieval._dense_scores(groups, centers.T, centers=True)
        cutoff = np.minimum(approx.max(axis=0), min(1, threshold)) - 2 * error
        keep[start : start + len(rows)] = (approx >= cutoff).any(axis=1)
    return order[keep[order]]


def _ivf_contenders(
    order,
    groups,
    targets,
    queries,
    threshold,
    screen,
    *,
    scores=None,
    known=None,
    order_labels=None,
):
    """Keep every possible group or cosine hit for unresolved interests.

    In a single-part space the retrieval vectors are the centers. Their
    scores bound both threshold hits and nearest fallback ties. Evaluate
    the survivors with the ordinary scalar-equivalent kernel.
    """
    if screen is None or len(queries) != 1:
        return order
    index, cols, centers, _ = queries[0]
    if not isinstance(index, retrieval.DenseIndex) or index.starts is not None:
        return order
    signal, refs = screen
    if len(cols) != len(targets) or len(order) != len(signal.indices):
        return order
    positive = [v for v, w in refs if w > 0]
    columns = {
        v.tobytes(): i
        for i, v in enumerate(positive)
        if isinstance(v, np.ndarray) and v.dtype == np.float32
    }
    if any(v.tobytes() not in columns for v in centers):
        return order

    # Allow both float32 reduction orders and the post-dot inverse norm.
    error = 8 * centers.shape[1] * np.finfo(np.float32).eps
    if (
        scores is not None
        and known is not None
        and signal.probe_units is not None
    ):
        slots, units = signal.probe_units
        possible = np.zeros(len(signal.skipped), dtype=bool)
        slot_labels = groups.codes_for(slots)
        for center, target in zip(centers, targets, strict=True):
            values = units[:, columns[center.tobytes()]]
            has_label = False
            if target >= 0:
                hit_docs = slots[slot_labels == target]
                if len(hit_docs):
                    has_label = True
                    hit_known = known[hit_docs]
                    unseen = hit_docs[~hit_known]
                    if len(unseen):
                        u_scores = scores[unseen]
                        possible[unseen[u_scores == u_scores.max()]] = True
                    seen = hit_docs[hit_known]
                    if len(seen):
                        s_scores = scores[seen]
                        possible[seen[s_scores == s_scores.max()]] = True
            if has_label:
                cutoff = threshold - 2 * error
                possible[slots[(values >= cutoff) & (slot_labels != target)]] = True
            else:
                cutoff = min(threshold, float(values.max())) - 2 * error
                possible[slots[values >= cutoff]] = True
        return order[possible[order]]

    labels = groups.codes_for(order) if order_labels is None else order_labels

    wanted = np.zeros(groups.code_count, dtype=bool)
    wanted[targets[targets >= 0]] = True
    hits = wanted[labels]
    possible = np.zeros(len(signal.skipped), dtype=bool)
    if signal.probe_units is not None:
        slots, units = signal.probe_units
        for center in centers:
            values = units[:, columns[center.tobytes()]]
            cutoff = min(threshold, float(values.max())) - 2 * error
            possible[slots[values >= cutoff]] = True
    else:
        # With only row maxima available we need a guaranteed label hit
        # for every interest to rule out below-threshold fallback winners.
        if np.any(targets < 0) or len(np.unique(labels[hits])) != wanted.sum():
            return order
        possible[signal.indices] = signal.raw >= threshold - error
    return order[hits | possible[order]]


def _dense_reservations(
    documents, selection, order, scores, known, window, limit, queries, screen=None
):
    count = len(selection.interests)
    discovery = selection.discovery_count(limit)
    groups = selection.groups
    threshold = selection.options.interest_similarity
    aligned = isinstance(groups, feed.InventoryGroups) and groups.aligned(documents)
    if aligned:
        targets = np.array([groups.vocab.get(g, -1) for g in selection.interests])
    else:
        targets = np.array(list(selection.interests), dtype=object)

    def evaluate(indices):
        if aligned:
            labels = groups.codes_for(indices)
        else:
            labels = np.array(
                [groups[documents[i]["id"]] for i in indices], dtype=object
            )
        sims = _affinities(
            documents, indices, queries, len(targets), threshold=threshold
        )
        return sims, (sims >= threshold) | (labels[:, None] == targets)

    def novel(indices, sims, hits):
        return ~hits.any(axis=1) & ~np.isnan(sims).all(axis=1) & ~known[indices]

    # Bound the center gathers and pairwise results even for wide profiles
    # and requests whose diversity window spans thousands of candidates.
    width = max((v.shape[1] for _, _, v, _ in queries), default=1)
    tile_size = min(retrieval.TILE, max(1, (12 << 20) // (6 * width + 32 * count)))
    window = window[:tile_size]
    # A hit in the score prefix wins globally. Only unresolved interests and
    # unfilled discovery slots require a full scan.
    sims, hits = evaluate(window)
    reps = {}
    if count > 1:
        for col in np.flatnonzero(hits.any(axis=0)):
            reps[col] = window[hits[:, col].argmax()]
    found = window[novel(window, sims, hits)][:discovery]
    missing = [j for j in range(count) if j not in reps] if count > 1 else []
    order_labels = None
    if screen is not None and aligned and len(found) < discovery:
        # Discovery excludes known items and every matching label. Check the
        # best remaining rows first, preserving score and permutation order.
        order_labels = groups.codes_for(order)
        familiar = np.zeros(groups.code_count, dtype=bool)
        familiar[targets[targets >= 0]] = True
        other = order[~(familiar[order_labels] | known[order])]
        probe = _top_k_stable(other, scores[other], max(discovery, 64))
        if len(probe):
            sims, hits = evaluate(probe)
            found = probe[novel(probe, sims, hits)][:discovery]
    if missing or len(found) < discovery:
        winners = {}
        novel_mask = (
            np.zeros(len(documents), dtype=bool) if len(found) < discovery else None
        )
        if novel_mask is None and len(missing) < count:
            interests = list(selection.interests.values())
            queries = _interest_spaces(
                documents, selection, [interests[j] for j in missing]
            )
            targets = targets[missing]
        if novel_mask is None and aligned:
            order = _ivf_contenders(
                order,
                groups,
                targets,
                queries,
                threshold,
                screen,
                scores=scores,
                known=known,
                order_labels=order_labels,
            )
        if (
            novel_mask is None
            and aligned
            and np.all(targets < 0)
            and len(queries) == 1
            and len(queries[0][1]) == len(targets)
        ):
            order = _possible_reps(documents, order, queries[0], threshold)
        columns = (
            list(enumerate(missing))
            if novel_mask is None
            else [(j, j) for j in missing]
        )
        prefer = selection.options.prefer_unseen
        for start in range(0, len(order), tile_size):
            tile = order[start : start + tile_size]
            sims, hits = evaluate(tile)
            if novel_mask is not None:
                novel_mask[tile] = novel(tile, sims, hits)
            for col, j in columns:
                matches = hits[:, col]
                if matches.any():
                    affinity = np.inf
                else:
                    affinity = np.fmax.reduce(sims[:, col])
                    if not affinity > 0:
                        continue
                    matches = sims[:, col] == affinity
                candidates = tile[matches]
                if prefer and not known[candidates].all():
                    candidates = candidates[~known[candidates]]
                i = candidates[scores[candidates].argmax()]
                key = (affinity, not (prefer and known[i]), scores[i])
                if j not in winners or key > winners[j]:
                    winners[j], reps[j] = key, i
        if novel_mask is not None:
            choices = order[novel_mask[order]]
            found = _top_k_stable(choices, scores[choices], discovery)
    return [reps[j] for j in sorted(reps)] + list(found)


def _shortlist(documents, order, scores, selection, limit, budget, *, screen=None):
    options = selection.options
    if selection.control or len(order) <= budget:
        return order[np.argsort(-scores[order], kind="stable")[:budget]]
    known_ids = selection.seeds | selection.interacted | selection.seen.keys()
    known = np.zeros(len(documents), dtype=bool)
    columnar = hasattr(documents, "positions")
    if known_ids:
        if columnar:
            known[documents.positions(known_ids)] = True
        else:
            known[:] = [d["id"] in known_ids for d in documents]
    preferred = known if options.prefer_unseen and known_ids else None
    small = len(order) <= max(256, budget * 4)
    reserve = len(selection.interests) > 1 or selection.discovery_count(limit)
    queries = (
        _interest_spaces(documents, selection, selection.interests.values())
        if reserve and columnar and not small
        else None
    )
    if not small and reserve and queries is None and len(selection.interests) == 1:
        # A single hybrid interest only reserves discovery slots. Usually a
        # stable prefix supplies them, without sorting every probed candidate.
        window = _priority_top(order, scores, preferred, max(4 * budget, 16 * limit))
        reserved = _scalar_reservations(documents, selection, window, limit)
        if len(reserved) < reserve and len(window) < len(order):
            window = _priority_top(order, scores, preferred, len(order))
            reserved = _scalar_reservations(documents, selection, window, limit)
    elif small or (reserve and queries is None):
        window = _priority_top(order, scores, preferred, len(order))
        reserved = (
            _scalar_reservations(documents, selection, window, limit) if reserve else []
        )
    else:
        # More active groups need a wider prefix to find all representatives.
        size = max(4 * budget, 16 * limit) if options.diverse or reserve else budget
        if reserve:
            size = max(size, min(1024, 64 * len(selection.interests)))
        window = _priority_top(order, scores, preferred, size)
        reserved = (
            _dense_reservations(
                documents,
                selection,
                order,
                scores,
                known,
                window,
                limit,
                queries,
                screen,
            )
            if reserve
            else []
        )
    if options.diverse:
        leaders = _leaders(
            documents,
            selection.groups,
            reserved,
            window,
            order,
            scores,
            preferred,
            limit,
        )
        reserved = leaders + reserved
    return list(dict.fromkeys(chain(reserved, window[:budget])))[:budget]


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
    *,
    past=(),
):
    """Score authorized documents, then keep a bounded, fillable shortlist."""
    options, control = selection.options, selection.control
    if not documents or control == "no_feed":
        return [], []
    doc_len = len(documents)
    dirty: list[np.ndarray] | None = []
    if (
        doc_len <= 2_097_152
        and (not matches or hasattr(documents, "tag_positions"))
        and (
            control
            or not options.prefer_unseen
            or not selection.seen
            or hasattr(documents, "positions")
        )
    ):
        abuf = getattr(_tls, "adjust_buf", None)
        if abuf is None or len(abuf) < doc_len:
            abuf = _tls.adjust_buf = np.zeros(doc_len, dtype=np.float64)
        adjust = abuf[:doc_len]
    else:
        adjust = np.zeros(doc_len)
        dirty = None

    try:
        if matches and hasattr(documents, "tag_positions"):
            for key, rule in matches.items():
                label = context.get(key)
                if isinstance(label, str):
                    pos = documents.tag_positions(rule["document_field"], label)
                    if len(pos):
                        adjust[pos] += rule["boost"]
                        if dirty is not None:
                            dirty.append(pos)
        elif matches:
            adjust += [
                _context_score(d["metadata"], context, matches) for d in documents
            ]
        budget = min(doc_len, max(MAX_CANDIDATES, limit))
        if not control and options.prefer_unseen and selection.seen:
            if hasattr(documents, "positions"):
                recent = [
                    doc
                    for doc, (_, last) in selection.seen.items()
                    if selection.now - last <= options.recent_seconds
                ]
                if recent:
                    pos = documents.positions(recent)
                    if len(pos):
                        adjust[pos] -= 0.35
                        if dirty is not None:
                            dirty.append(pos)
            else:
                for i, d in enumerate(documents):
                    seen = selection.seen.get(d["id"])
                    if seen and selection.now - seen[1] <= options.recent_seconds:
                        adjust[i] -= 0.35

        def shortlist(order, scores):
            return _shortlist(documents, order, scores, selection, limit, budget)

        predictions = {}
        if control in ("popular", "recent", "random"):
            order = rng.permutation(doc_len)
            if control != "random":
                field = "popularity" if control == "popular" else "published"
                order = sorted(order, key=lambda i: -(documents[i].get(field) or 0))
            indices = order[:budget]
            scores, signals = adjust, {}
        else:
            # An adaptive model can independently introduce candidates from
            # extra spaces. Compute dense priors for that whole comparison set.
            retrieval_options = options
            pre_graph = {}
            extra = adaptive_refs.keys() - interests.keys() if adaptive_refs else set()
            if adaptive_refs and extra and options.retrieval_mode == "cascade":
                if indexes and all(
                    s in indexes and indexes[s].kind == "graph" for s in extra
                ):
                    # Keep the baseline prior independent of the adaptive graph.
                    # Only its reached rows are needed for the dense probe.
                    for space in sorted(extra):
                        signal = retrieval.graph_signal(
                            documents, space, adaptive_refs[space], indexes[space]
                        )
                        if signal is not None:
                            pre_graph[space] = signal
                else:
                    from dataclasses import replace

                    retrieval_options = replace(options, retrieval_mode="exact")

            def retrieve(order):
                return retrieval.rank_scores(
                    documents,
                    interests,
                    indexes,
                    retrieval_options,
                    budget,
                    order,
                    adjust,
                    shortlist,
                    **({"reuse": pre_graph} if pre_graph else {}),
                )

            if (
                retrieval_options.retrieval_mode == "cascade"
                and doc_len >= 100_000
                and indexes
                and any(
                    getattr(indexes.get(s), "ivf", None) is not None for s in interests
                )
            ):
                # The permutation is only needed for shortlisting. Generate the
                # same RNG stream while the worker reads and scores dense lists.
                pending = retrieval.run_background(rng.permutation, doc_len)
                scores, candidates, signals = retrieve(pending)
                order = pending.result()
            else:
                order = rng.permutation(doc_len)
                scores, candidates, signals = retrieve(order)
            screen = None
            if len(signals) == 1:
                space, signal = next(iter(signals.items()))
                if signal.skipped is not None:
                    screen = signal, interests[space]
            indices = _shortlist(
                documents, candidates, scores, selection, limit, budget, screen=screen
            )
            stats["rerank_pool"] = len(candidates)
            if scorer is not None:
                original = set(indices)
                signals.update(pre_graph)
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
                utility = np.zeros(doc_len)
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
            stats["scored"] = {name: sig.member_count for name, sig in signals.items()}
            stats["reference_count"] = max(
                (len(v) for v in interests.values()), default=0
            )
        evidence = retrieval.evidence(indices, signals)
        docs = [documents[i] for i in indices]
        pool: list[dict] = [
            {
                "source": control or "prior",
                "document_id": d["id"],
                "document_revision": d["revision"],
                "prior": float(scores[i]),
                "signals": evidence[i],
                **(
                    {"objective_probability": predictions[i]}
                    if i in predictions
                    else {}
                ),
                "features": _metadata_features(d["metadata"]),
            }
            for i, d in zip(indices, docs, strict=True)
        ]
        if any(s.via is not None for s in signals.values()):
            weights = options.space_weights or {}
            for card in pool:
                best = 0.0
                for name, signal in card["signals"].items():
                    if "via_document_id" in signal:
                        contribution = weights.get(name, 1.0) * signal["positive"]
                        if contribution > best:
                            card["via_document_id"] = signal["via_document_id"]
                            best = contribution
    finally:
        if dirty:
            for pos in dirty:
                adjust[pos] = 0.0
    # Reuse the scalar-equivalent pairwise kernel for dense IVF evidence.
    affinities = None
    count = len(selection.interests)
    if 3 <= count <= 32 and any(s.skipped is not None for s in signals.values()):
        queries = _interest_spaces(documents, selection, selection.interests.values())
        if queries and len(queries) == 1:
            affinities = _affinities(documents, np.asarray(indices), queries, count)
    feed.annotate(pool, docs, selection, past, affinities=affinities)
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


def _serving_workspace(model: bytes):
    from vowpalwabbit import Workspace

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "policy.vw")
        path.write_bytes(model)
        return Workspace(arg_list=["--quiet", "-i", str(path)])


def _finish_workspace(ws):
    with suppress(Exception):
        ws.finish()


def _get_thread_workspace(model: bytes):
    """VW mutates example buffers during prediction. Each worker owns its models."""
    cache = getattr(_tls, "vw_cache", None)
    if cache is None:
        cache = _tls.vw_cache = OrderedDict()
    entry = cache.get(model)
    if entry is not None:
        cache.move_to_end(model)
        return entry[0]

    ws = _serving_workspace(model)
    # The thread releases its cache when it exits. weakref.finalize also runs
    # at interpreter exit for surviving workers, before native module teardown.
    cache[model] = ws, weakref.finalize(cache, _finish_workspace, ws)
    if len(cache) > 2:
        _, (_, finish) = cache.popitem(last=False)
        finish()
    return ws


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
        return signals.score_pool(
            _get_thread_workspace(model), signal_model, actor, shared, cards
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
        past=past,
    )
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
    workspace = None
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
            if workspace is None:
                workspace = _get_thread_workspace(model)
            distribution = workspace.predict("\n".join([*lines, slot]))[-1]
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
        if "via_document_id" in chosen:
            items[-1]["via_document_id"] = chosen["via_document_id"]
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
        if "via_document_id" in candidate:
            pool[i]["via_document_id"] = candidate["via_document_id"]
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
