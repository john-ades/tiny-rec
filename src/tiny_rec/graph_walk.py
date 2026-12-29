"""Sparse, level-synchronous graph propagation over signed catalog vertex codes."""

import numpy as np

GRAPH_ALPHA = 0.30
GRAPH_EPS = 1.5e-4
GRAPH_BETA = 0.35
GRAPH_MAX_HOPS = 6
MAX_WALK_EDGES = 16_384
NO_VIA = -2147483648  # -1 is a valid delta vertex.


def _seeds(index, refs, positive):
    # Merge repeated vertices before the degree test. An ephemeral anchor
    # injects its share directly into the first hop, with no named source.
    seeds = {}
    anchors = {}
    total = 0.0
    for ref, weight in refs:
        if not weight or (weight > 0) != positive:
            continue
        mass = abs(float(weight))
        total += mass
        if isinstance(ref, dict):
            resolved = [(index.vertex(key), w) for key, w in ref.items()]
            degree = sum(w for code, w in resolved if code is not None)
            for code, w in resolved:
                if code is not None:
                    anchors[code] = anchors.get(code, 0.0) + mass * w / degree
        else:
            code = index.vertex(ref[1])
            if code is not None:
                seeds[code] = seeds.get(code, 0.0) + mass
    codes = np.fromiter(seeds, np.int32)
    residual = np.fromiter(seeds.values(), np.float64)
    if total:
        residual /= total
    return codes, residual, anchors, total


def _winners(index, tags, strengths, starts):
    # Each group is ordered by delivery strength. Resolve just the tied
    # maxima lexically, since signed codes can change during compaction.
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = len(tags) - 1
    via = tags[ends]
    best = strengths[ends]
    equal = np.empty(len(tags), bool)
    equal[0] = False
    np.equal(strengths[1:], strengths[:-1], out=equal[1:])
    ties = (ends > starts) & (best > 0) & equal[ends]
    for group in np.flatnonzero(ties):
        end = ends[group]
        first = end - 1
        while first > starts[group] and strengths[first - 1] == best[group]:
            first -= 1
        via[group] = min(tags[first : end + 1].tolist(), key=index.identifier)
    return via, best


def _merge(index, targets, delivery, tags, seen, reserve, via, best):
    # Carry past winners into this level without pushing past mass again.
    # Sorting by delivered mass within each vertex makes summation independent
    # of the ordering of base, delta, and latent vertices.
    # Negative strengths carry mass but cannot win an attribution. Reuse
    # the delivery buffer for the sort to keep scratch proportional to the
    # current frontier with a small constant.
    if tags is not None:
        np.negative(delivery, out=delivery, where=(tags == targets) | (tags == NO_VIA))
    if len(seen):
        targets = np.concatenate((targets, seen))
        if tags is not None:
            tags = np.concatenate((tags, via))
            strengths = np.concatenate((delivery, best))
        else:
            strengths = np.concatenate((delivery, np.zeros(len(seen))))
    else:
        strengths = delivery
    order = np.lexsort((strengths, targets)).astype(np.int32)
    targets = targets[order]
    starts = np.flatnonzero(np.r_[True, targets[1:] != targets[:-1]]).astype(np.int32)
    codes = targets[starts]
    del targets
    strengths = strengths[order]
    if tags is not None:
        tags = tags[order]
        via, best = _winners(index, tags, strengths, starts)
        via[best < 0] = NO_VIA
        if len(seen):
            strengths[order >= len(delivery)] = 0
        np.abs(strengths, out=strengths)
    residual = np.add.reduceat(strengths, starts)
    accumulated = residual.copy()
    if len(seen):
        accumulated[np.searchsorted(codes, seen)] += reserve
    return codes, residual, accumulated, via, best


def _budget(index, codes, push, residual, degree, remaining):
    """Admit whole neighborhoods before allocating any edge-sized buffers."""
    counts = index.out_count(codes[push])
    valid = counts > 0
    if not valid.all():
        push, counts = push[valid], counts[valid]
    cost = int(counts.sum())
    if cost <= remaining:
        return push, remaining - cost

    fits = counts <= remaining
    push, counts = push[fits], counts[fits]
    cost = int(counts.sum())
    if cost <= remaining:
        return push, remaining - cost

    priority = residual[push] / np.maximum(degree[push], counts)
    order = np.argsort(-priority, kind="stable")
    ranked = priority[order]
    # Signed codes can change at compaction. Resolve IDs only inside ties.
    tied = ranked[1:] == ranked[:-1]
    if tied.any():
        bounds = np.flatnonzero(np.diff(tied, prepend=False, append=False))
        for first, last in bounds.reshape(-1, 2):
            run = order[first : last + 1]
            run[:] = sorted(run, key=lambda i: index.identifier(int(codes[push[i]])))

    admitted = []
    for i in order:
        count = int(counts[i])
        if count <= remaining:
            admitted.append(push[i])
            remaining -= count
            if not remaining:
                break
    return np.asarray(admitted, np.intp), remaining


def walk(index, refs, *, positive: bool):
    """Return sorted reached codes, debiased reserves, and optional explanations."""
    seeds, residual, anchors, total = _seeds(index, refs, positive)
    codes = seeds
    seen = np.empty(0, np.int32)
    reserve = np.empty(0, np.float64)
    via = np.empty(0, np.int32)
    best = np.empty(0, np.float64)
    remaining = MAX_WALK_EDGES
    for hop in range(GRAPH_MAX_HOPS):
        if not remaining or (not len(codes) and not anchors):
            break
        degree = index.out_degree(codes).astype(np.float64, copy=False)
        push = np.flatnonzero((degree > 0) & (residual >= GRAPH_EPS * degree))
        if len(push):
            push, remaining = _budget(index, codes, push, residual, degree, remaining)
        if not len(push) and not (hop == 0 and anchors):
            break
        sources = codes[push]
        shares = (1 - GRAPH_ALPHA) * residual[push] / degree[push]
        if len(sources):
            parents, targets, weights = index.expand(sources)
            delivery = shares[parents] * weights
            del weights
        else:
            parents = targets = np.empty(0, np.int32)
            delivery = np.empty(0, np.float64)
        tags = None
        if positive:
            if hop == 0:
                labels = sources
            elif hop == 1:
                labels = sources.copy()
                labels[np.isin(sources, seeds, assume_unique=True)] = NO_VIA
            else:
                # A direct attribution may explain the reached item itself
                # but can never be forwarded as a multi-hop bridge.
                labels = np.where(best[push] > 0, via[push], NO_VIA)
            tags = labels[parents]
        del parents
        if hop == 0 and anchors:
            extra = np.fromiter(anchors.values(), np.float64)
            extra *= (1 - GRAPH_ALPHA) / total
            targets = np.concatenate((targets, np.fromiter(anchors, np.int32)))
            delivery = np.concatenate((delivery, extra))
            if tags is not None:
                tags = np.concatenate((tags, np.full(len(extra), NO_VIA, np.int32)))

        codes, residual, reserve, via, best = _merge(
            index, targets, delivery, tags, seen, reserve, via, best
        )
        del targets, delivery, tags
        if hop == 0 and positive:
            # Any valid multi-hop delivery outranks even the best direct seed.
            best[best > 0] = 0
        seen = codes

    # Absorbing after each scatter counts the final level and halted vertices
    # exactly once, while excluding the initial mass at hop zero.
    if len(seen):
        reserve *= GRAPH_ALPHA
        degree = index.in_degree(seen)
        reserve /= np.power(
            degree,
            GRAPH_BETA,
            dtype=np.float64,
            where=degree > 0,
            out=np.ones_like(reserve),
        )
    return seen, reserve, via if positive else None
