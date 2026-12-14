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


def score(docs, indices, space, refs, indexes):
    kind = docs[indices[0]]["blocks"][space].kind
    n = len(indices)
    best = np.zeros(n)
    total = np.zeros(n)
    penalty = np.zeros(n)
    raw = np.full(n, -np.inf)
    strongest = np.zeros(n)
    mass = 0.0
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
    for start in range(0, len(refs), 32):
        batch = refs[start : start + 32]
        weights = np.asarray([w for _, w in batch])
        if kind == "dense":
            sims = parts @ np.stack([v for v, _ in batch]).T
            if starts is not None:
                sims = np.maximum.reduceat(sims, starts, axis=0)
        elif kind == "sparse":
            sims = np.column_stack(
                [sparse_scores(blocks, ids, indexes[space], v) for v, _ in batch]
            )
        else:
            sims = np.asarray(
                [[max(maxsim(q, m) for m in b.rows) for q, _ in batch] for b in blocks]
            )
        raw = np.maximum(raw, sims.max(axis=1))
        sims = np.maximum(sims, 0.0)
        if kind == "sparse":
            sims = sims / (1 + sims)
        elif kind == "multivector":
            sims = sims / np.array([len(v) for v, _ in batch])
        np.minimum(sims, 1.0, out=sims)
        strongest = np.maximum(strongest, sims.max(axis=1))
        evidence = sims * weights
        pos = weights > 0
        best = np.maximum(best, evidence.max(axis=1))
        total += evidence[:, pos].sum(axis=1)
        mass += float(weights[pos].sum())
        penalty = np.minimum(penalty, evidence.min(axis=1))
    return Signal(
        kind,
        np.asarray(indices),
        raw,
        strongest,
        0.6 * best + 0.4 * total / max(1.0, mass),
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


def rank_scores(docs, refs, indexes, options, budget, order, adjust, shortlist):
    """Return scores, reranked indices and compact evidence for the selected pool."""
    signals = {}
    late = {}
    for space, queries in sorted(refs.items()):
        if not queries or options.space_weights and space not in options.space_weights:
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
