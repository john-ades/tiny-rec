"""Independent space retrieval. All candidate indices refer to eligible rows only."""

from dataclasses import dataclass

import numpy as np

from .vectors import maxsim


@dataclass
class Signal:
    kind: str
    indices: np.ndarray
    raw: np.ndarray
    similarity: np.ndarray
    positive: np.ndarray
    negative: np.ndarray

    @property
    def score(self):
        return self.positive + self.negative


@dataclass
class DenseIndex:
    ids: tuple[str, ...]
    matrix: np.ndarray
    starts: np.ndarray | None


def dense_matrix(blocks):
    parts = np.stack([v for b in blocks for v in b.rows])
    starts = (
        None
        if len(parts) == len(blocks)
        else np.cumsum([0] + [len(b.rows) for b in blocks[:-1]])
    )
    return parts, starts


def build_indexes(docs, spaces):
    """Cache by catalog generation. Keep each dense vector in one backing matrix."""
    from collections import defaultdict

    indexes = {}
    by_space = defaultdict(list)
    for doc in docs.values():
        for space in doc["blocks"]:
            if spaces[space][0] != "multivector":
                by_space[space].append(doc)
    for space, items in by_space.items():
        kind = spaces[space][0]
        blocks = [d["blocks"][space] for d in items]
        if kind == "sparse":
            terms = defaultdict(list)
            for doc, b in zip(items, blocks, strict=True):
                for n, row in enumerate(b.rows):
                    for term, value in row.items():
                        terms[term].append((doc["id"], n, value))
            indexes[space] = terms
        else:
            matrix, starts = dense_matrix(blocks)
            matrix.flags.writeable = False
            indexes[space] = DenseIndex(tuple(d["id"] for d in items), matrix, starts)
            pos = 0
            for d, b in zip(items, blocks, strict=True):
                end = pos + len(b.rows)
                b.rows = list(matrix[pos:end])
                if len(b.rows) == 1:
                    d["center"][space] = b.rows[0]
                pos = end
    return indexes


def sparse_scores(docs, ids, index, query):
    # Postings store app-local IDs. Filter before accumulating any term weight.
    scores = {}
    for term, weight in query.items():
        for doc, part, value in index.get(term, ()):
            if doc in ids:
                key = (ids[doc], part)
                scores[key] = scores.get(key, 0.0) + weight * value
    return np.asarray(
        [
            max(scores.get((i, j), 0.0) for j in range(len(b.rows)))
            for i, b in enumerate(docs)
        ]
    )


def _matrix_scores(blocks, batch):
    # Uniform short matrices fit a bounded batched multiply. Keep the blocked
    # path for long, multiple or heterogeneous parts.
    shape = blocks[0].rows[0].shape
    if len(blocks) * shape[0] * max(
        shape[1], max(len(q) for q, _ in batch)
    ) <= 1_000_000 and all(
        len(b.rows) == 1 and b.rows[0].shape == shape for b in blocks
    ):
        rows = np.stack([b.rows[0].T for b in blocks])
        return np.column_stack(
            [(q @ rows).max(axis=2).sum(axis=1, dtype=np.float64) for q, _ in batch]
        )
    return np.asarray(
        [[max(maxsim(q, m) for m in b.rows) for q, _ in batch] for b in blocks]
    )


def score(docs, indices, space, refs, indexes):
    kind = docs[indices[0]]["blocks"][space].kind
    n = len(indices)
    raw = np.full(n, -np.inf)
    strongest = np.zeros(n)
    index = indexes.get(space) if indexes else None
    if (
        isinstance(index, DenseIndex)
        and len(indices) == len(index.ids)
        and index.ids == tuple(docs[i]["id"] for i in indices)
    ):
        # Only reuse a full matrix when every row is currently authorized.
        parts, starts = index.matrix, index.starts
    else:
        blocks = [docs[i]["blocks"][space] for i in indices]
        if kind == "dense":
            parts, starts = dense_matrix(blocks)
        elif kind == "sparse":
            ids = {docs[i]["id"]: j for j, i in enumerate(indices)}

    def _sims(batch):
        nonlocal raw, strongest
        if kind == "dense":
            sims = parts @ np.stack([v for v, _ in batch]).T
            if starts is not None:
                sims = np.maximum.reduceat(sims, starts, axis=0)
        elif kind == "sparse":
            sims = np.column_stack(
                [sparse_scores(blocks, ids, indexes[space], v) for v, _ in batch]
            )
        else:
            sims = _matrix_scores(blocks, batch)
        raw = np.maximum(raw, sims.max(axis=1))
        sims = np.maximum(sims, 0.0)
        if kind == "sparse":
            sims = sims / (1 + sims)
        elif kind == "multivector":
            sims = sims / np.array([len(v) for v, _ in batch])
        np.minimum(sims, 1.0, out=sims)
        strongest = np.maximum(strongest, sims.max(axis=1))
        if kind == "dense" and n >= 8:
            # Remove shared anisotropic cone offset using only currently eligible items.
            base = np.minimum(0.78, np.quantile(sims, 0.30, axis=0))
            adj = np.maximum(0.0, sims - base) / np.maximum(1e-6, 1.0 - base)
        else:
            adj = sims
        return sims, adj

    pos_refs = [r for r in refs if r[1] > 0]
    neg_refs = [r for r in refs if r[1] < 0]
    tau = 0.06
    best = np.zeros(n)
    pos_raw_max = np.zeros(n)
    pmax = np.full(n, -np.inf)
    gate_sum = np.zeros(n)
    gate_val = np.zeros(n)
    for start in range(0, len(pos_refs), 32):
        batch = pos_refs[start : start + 32]
        pw = np.asarray([w for _, w in batch])
        raw_s, adj_s = _sims(batch)
        pos_raw_max = np.maximum(pos_raw_max, raw_s.max(axis=1))
        best = np.maximum(best, (adj_s * pw).max(axis=1))
        bmax = adj_s.max(axis=1)
        new_max = np.maximum(pmax, bmax)
        rescale = np.where(np.isfinite(pmax), np.exp((pmax - new_max) / tau), 0.0)
        gates = np.exp((adj_s - new_max[:, None]) / tau) * pw
        gate_sum = gate_sum * rescale + gates.sum(axis=1)
        gate_val = gate_val * rescale + (gates * adj_s).sum(axis=1)
        pmax = new_max
    positive = (
        0.6 * best + 0.4 * gate_val / np.maximum(1.0, gate_sum)
        if pos_refs
        else np.zeros(n)
    )

    penalty = np.zeros(n)
    neg_adj_max = np.zeros(n)
    for start in range(0, len(neg_refs), 32):
        batch = neg_refs[start : start + 32]
        nw = np.asarray([w for _, w in batch])
        raw_s, adj_s = _sims(batch)
        neg_adj_max = np.maximum(neg_adj_max, adj_s.max(axis=1))
        if pos_refs:
            # Attenuate collateral overlap when an item matches a positive hobby much more strongly.
            excess = np.maximum(0.0, adj_s - 0.5 * np.maximum(0.0, pmax[:, None]))
            eff_s = np.where(raw_s >= pos_raw_max[:, None], adj_s, adj_s * excess)
        else:
            eff_s = adj_s
        penalty = np.minimum(penalty, (eff_s * nw).min(axis=1))
    if pos_refs and neg_refs:
        # An item closer to an explicit dislike than to any positive hobby loses positive rescue as neg -> 1.
        positive = np.where(neg_adj_max > pmax, positive * (1.0 - neg_adj_max), positive)

    return Signal(
        kind,
        np.asarray(indices),
        raw,
        strongest,
        positive,
        penalty,
    )


def fuse(n, signals, weights):
    sums = np.zeros(n)
    mass = np.zeros(n)
    for space, signal in signals.items():
        w = weights[space] if weights else 1.0
        sums[signal.indices] += np.clip(signal.score, -1.0, 1.0) * w
        mass[signal.indices] += w
    return np.divide(sums, mass, out=sums, where=mass > 0), mass > 0


def rank_scores(
    docs, refs, indexes, options, budget, order, adjust, shortlist, *, reuse=None
):
    """Return scores, reranked indices and compact evidence for the selected pool."""
    signals = {}
    late = {}
    for space, queries in sorted(refs.items()):
        if not queries or options.space_weights and space not in options.space_weights:
            continue
        if reuse and space in reuse:
            signals[space] = reuse[space]
            continue
        indices = [i for i, d in enumerate(docs) if space in d["blocks"]]
        if not indices:
            continue
        if docs[indices[0]]["blocks"][space].kind == "multivector":
            late[space] = indices
        else:
            signals[space] = score(docs, indices, space, queries, indexes)
    n = len(docs)
    weights = options.space_weights
    candidates = order
    cascade = late and signals and options.retrieval_mode == "cascade" and n > budget
    if cascade:
        initial, matched = fuse(n, signals, weights)
        keep = np.zeros(n, dtype=bool)
        prelim = initial + adjust
        keep[order[np.argsort(-prelim[order], kind="stable")[:budget]]] = True
        keep[shortlist(order, prelim)] = True
        for channel in signals.values():
            local = np.full(n, -np.inf)
            local[channel.indices] = channel.score
            keep[
                order[
                    np.argsort(-local[order], kind="stable")[
                        : min(budget, len(channel.indices))
                    ]
                ]
            ] = True
        for indices in late.values():
            # An item with no cheaper comparable signal needs direct MaxSim.
            keep[indices] |= ~matched[indices]
        candidates = order[keep[order]]
    for space, indices in late.items():
        if cascade:
            indices = [i for i in indices if keep[i]]
        if indices:
            signals[space] = score(docs, indices, space, refs[space], indexes)
    scores = fuse(n, signals, weights)[0] + adjust if signals else adjust
    return scores, candidates, signals


def evidence(indices, signals):
    result = {int(i): {} for i in indices}
    for space, s in signals.items():
        positions = np.searchsorted(s.indices, indices)
        for i, p in zip(indices, positions, strict=True):
            if p < len(s.indices) and s.indices[p] == i:
                result[i][space] = {
                    "kind": s.kind,
                    "raw": float(s.raw[p]),
                    "similarity": float(s.similarity[p]),
                    "positive": float(s.positive[p]),
                    "negative": float(s.negative[p]),
                }
    return result


def _matrix_proposals(docs, refs, budget, order):
    """Use pooled rows to propose late-interaction matches beyond the cheap lists."""
    from .vectors import Block, center

    for space, queries in refs.items():
        indices = [i for i, d in enumerate(docs) if space in d["blocks"]]
        if not indices or docs[indices[0]]["blocks"][space].kind != "multivector":
            continue
        rows = np.stack([docs[i]["center"][space] for i in indices])
        affinity = np.zeros(len(indices))
        for query, weight in queries:
            if weight > 0:
                pooled = center(Block("multivector", [query]))
                np.maximum(affinity, weight * (rows @ pooled), out=affinity)
        local = np.full(len(docs), -np.inf)
        local[indices] = affinity
        yield from order[
            np.argsort(-local[order], kind="stable")[: min(len(indices), budget)]
        ]


def expand(
    docs, refs, indexes, options, budget, order, adjust, shortlist, dense_ids, signals
):
    """Keep the dense selection and independently retrieve each admitted channel."""
    from dataclasses import replace

    # Bound incremental work per source to a quarter of the dense pool.
    depth = max(1, budget // 4)
    base = set(dense_ids)
    if refs.keys() - signals.keys():
        if options.retrieval_mode == "cascade" and len(docs) > budget:
            base.update(_matrix_proposals(docs, refs, depth, order))
        # Force the dense baseline and the independent proposals into MaxSim.
        _, _, channels = rank_scores(
            docs,
            refs,
            indexes,
            replace(options, space_weights=None),
            depth,
            order,
            adjust,
            lambda ids, scores: list(base.union(shortlist(ids, scores))),
            reuse=signals,
        )
        signals.update(channels)
    keep = np.zeros(len(docs), dtype=bool)
    keep[dense_ids] = True
    for name, channel in signals.items():
        if name not in refs:
            continue
        local = np.full(len(docs), -np.inf)
        local[channel.indices] = channel.score
        best = order[
            np.argsort(-local[order], kind="stable")[: min(depth, len(channel.indices))]
        ]
        keep[best] = True
    return order[keep[order]]
