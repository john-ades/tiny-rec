"""Immutable catalog graph. Document vertex codes share the catalog's row numbering."""

import math
from array import array
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from . import vectors


def _quantize(weights, dtype):
    # Round each coalesced weight independently. Preserve exceptional values
    # outside the positive half range, even on an otherwise half-precision shard.
    weights = np.asarray(weights, dtype=np.float32)
    if dtype == "float32":
        return weights
    with np.errstate(over="ignore", under="ignore"):
        half = weights.astype(np.float16)
    unsafe = ((half == 0) & (weights > 0)) | ~np.isfinite(half)
    if np.any(unsafe):
        return np.where(unsafe, weights, half)
    return half


def _gather(indptr, codes):
    """Expand just the CSR ranges of the pushing vertices."""
    starts = indptr[codes]
    lengths = indptr[codes + 1] - starts
    parents = np.repeat(np.arange(len(codes), dtype=np.int32), lengths)
    offsets = starts - (lengths.cumsum(dtype=np.int32) - lengths)
    return parents, np.arange(len(parents), dtype=np.int32) + offsets[parents]


class _Graph(Protocol):
    kind: str = "graph"
    __slots__ = ()

    def identifier(self, code) -> str: ...
    def neighbors(self, code) -> tuple[np.ndarray, np.ndarray]: ...
    def in_degree(self, codes) -> np.ndarray: ...
    def out_count(self, codes) -> np.ndarray: ...
    @property
    def n_docs(self) -> int: ...

    def get_block(self, code):
        return vectors.Block("graph", [("vertex", self.identifier(code))])

    def get_center(self, code):
        targets, weights = self.neighbors(code)
        # Tie-break in ID order regardless of where a document is stored.
        top = range(len(targets))
        if len(targets) > 64:
            cutoff = np.partition(weights, -64)[-64]
            tied = np.flatnonzero(weights == cutoff)
            if len(tied) > 128:
                # A uniform hub may have 100k equal neighbors. Base document
                # and latent codes each follow ID order, so only the first
                # 64 of either run can win. Include all small delta additions.
                codes = targets[tied]
                if not np.all(codes[1:] > codes[:-1]):
                    order = np.argsort(codes, kind="stable")
                    tied, codes = tied[order], codes[order]
                docs, latent = codes.searchsorted([0, self.n_docs])
                tied = np.concatenate(
                    (tied[: min(docs + 64, latent)], tied[latent : latent + 64])
                )
            top = np.concatenate((np.flatnonzero(weights > cutoff), tied))
        chosen = sorted(
            top, key=lambda i: (-float(weights[i]), self.identifier(int(targets[i])))
        )[:64]
        center = {self.identifier(code): 1.0}
        if chosen:
            incoming = self.in_degree(targets[chosen])
            for i, degree in zip(chosen, incoming, strict=True):
                center[self.identifier(int(targets[i]))] = float(
                    weights[i]
                ) / math.sqrt(max(1.0, float(degree)))
        norm = math.sqrt(sum(x * x for x in center.values()))
        return {key: value / norm for key, value in center.items()}


@dataclass(slots=True)
class GraphIndex(_Graph):
    ids: tuple[str, ...]
    id_to_row: dict[str, int]
    latent_ids: tuple[str, ...]
    latent_to_vertex: dict[str, int]
    indptr: np.ndarray
    targets: np.ndarray
    weights: np.ndarray
    w_out: np.ndarray
    w_in: np.ndarray
    doc_rows: np.ndarray | None
    doc_to_pos: np.ndarray | None
    public_count: int
    rounded: bytes = b""

    @property
    def n_docs(self):
        return len(self.ids)

    @property
    def doc_count(self):
        return self.n_docs if self.doc_rows is None else len(self.doc_rows)

    def has_doc_row(self, row):
        return self.doc_to_pos is None or self.doc_to_pos[row] >= 0

    def documents(self, codes):
        return codes[codes < self.n_docs]

    def matching(self, rows):
        if self.doc_to_pos is None:
            return np.arange(len(rows), dtype=np.int32)
        return np.flatnonzero(self.doc_to_pos[rows] >= 0)

    def vertex(self, key):
        row = self.id_to_row.get(key)
        if row is None:
            return self.latent_to_vertex.get(key)
        return row if self.has_doc_row(row) else None

    def identifier(self, code):
        return (
            self.ids[code]
            if code < self.n_docs
            else self.latent_ids[code - self.n_docs]
        )

    def in_degree(self, codes):
        return self.w_in[codes]

    def out_degree(self, codes):
        return self.w_out[codes]

    def out_count(self, codes):
        return (self.indptr[codes + 1] - self.indptr[codes]).astype(
            np.int32, copy=False
        )

    def neighbors(self, code):
        lo, hi = self.indptr[code : code + 2]
        return self.targets[lo:hi], self.weights[lo:hi]

    def expand(self, codes):
        parents, positions = _gather(self.indptr, codes)
        return parents, self.targets[positions], self.weights[positions]


def _build(segment, space, rows, tombstones):
    n = segment.n
    latent = {}

    def vertex(key):
        code = segment.id_to_row.get(key)
        return code if code is not None else latent.setdefault(key, n + len(latent))

    sources, targets, values = array("i"), array("i"), array("f")
    for source, target, w, rw in rows:
        if source in tombstones or target in tombstones:
            continue
        u, v = vertex(source), vertex(target)
        sources.append(u)
        targets.append(v)
        values.append(w)
        if rw:
            sources.append(v)
            targets.append(u)
            values.append(rw)

    size = n + len(latent)
    latent_ids = tuple(sorted(latent))
    src, dst = np.asarray(sources), np.asarray(targets)
    if latent:
        remap = np.empty(len(latent), np.int32)
        for i, key in enumerate(latent_ids, n):
            remap[latent[key] - n] = i
            latent[key] = i
        for codes in (src, dst):
            mask = codes >= n
            codes[mask] = remap[codes[mask] - n]
    # Sort and coalesce by ordered pair, summing before the storage cast.
    order = np.lexsort((dst, src))
    src, dst, weights = src[order], dst[order], np.asarray(values)[order]
    del order, sources, targets, values
    if len(src):
        first = np.flatnonzero((src[1:] != src[:-1]) | (dst[1:] != dst[:-1])) + 1
        if len(first) + 1 < len(src):
            start = np.r_[0, first]
            src, dst = src[start], dst[start]
            weights = np.add.reduceat(weights, start, dtype=np.float64)
    weights = _quantize(weights, segment.vector_dtype)
    indptr = np.empty(size + 1, np.int32)
    indptr[0] = 0
    np.cumsum(np.bincount(src, minlength=size), out=indptr[1:])
    total_out = np.bincount(src, weights, minlength=size)
    total_in = np.bincount(dst, weights, minlength=size)
    w_out, w_in = total_out.astype(np.float32), total_in.astype(np.float32)
    # A rounded sum cannot safely be used to subtract a heavy edge. Mark
    # these vertices so an edit can re-sum just their remaining neighbors.
    rounded = (total_out != w_out) | (total_in != w_in)
    if len(weights) and weights.min() < 1e-12:
        # Extreme dynamic ranges can also lose small terms in float64.
        tiny = weights < 1e-12
        rounded[src[tiny]] = rounded[dst[tiny]] = True
    members = (w_in[:n] > 0) | (w_out[:n] > 0)
    if space in segment.graph_rows:
        members[segment.graph_rows[space]] = True
    doc_rows = doc_to_pos = None
    if not members.all():
        doc_rows = np.flatnonzero(members).astype(np.int32)
        doc_to_pos = np.full(n, -1, np.int32)
        doc_to_pos[doc_rows] = np.arange(len(doc_rows), dtype=np.int32)
    for column in (indptr, dst, weights, w_out, w_in, doc_rows, doc_to_pos):
        if column is not None:
            column.flags.writeable = False
    return GraphIndex(
        segment.ids,
        segment.id_to_row,
        latent_ids,
        latent,
        indptr,
        dst,
        weights,
        w_out,
        w_in,
        doc_rows,
        doc_to_pos,
        int(np.count_nonzero(segment.public_mask & members)),
        np.packbits(rounded, bitorder="little").tobytes() if rounded.any() else b"",
    )


def load(db, app, segment):
    spaces = db.execute(
        "SELECT space FROM embedding_spaces WHERE app=? AND kind='graph' ORDER BY space",
        (app,),
    ).fetchall()
    if not spaces:
        return GraphState({}, {}, {})
    tombstones = {
        r[0]
        for r in db.execute(
            "SELECT id FROM documents WHERE app=? AND body IS NULL", (app,)
        )
    }
    indexes = {}
    for (space,) in spaces:
        rows = db.execute(
            """SELECT source_id,target_id,weight,reverse_weight FROM graph_edges
               WHERE app=? AND space=? AND alive=1""",
            (app, space),
        )
        index = _build(segment, space, rows, tombstones)
        if index.doc_count or index.latent_ids:
            indexes[space] = index
    return GraphState(indexes, indexes, {})


def _empty(segment):
    """Represent a graph space introduced after compaction without allocating N rows."""
    n = segment.n
    empty = np.empty(0, np.int32)
    degrees = np.broadcast_to(np.float32(0), n)
    return GraphIndex(
        segment.ids,
        segment.id_to_row,
        (),
        {},
        np.broadcast_to(np.int32(0), n + 1),
        empty,
        np.empty(0, segment.vector_dtype),
        degrees,
        degrees,
        empty,
        np.broadcast_to(np.int32(-1), n),
        0,
    )


def _base_code(index, name):
    row = index.id_to_row.get(name)
    return row if row is not None else index.latent_to_vertex.get(name)


def _base_weight(index, u, v):
    if u < 0 or v < 0:
        return 0.0
    targets, weights = index.neighbors(u)
    i = targets.searchsorted(v)
    return float(weights[i]) if i < len(targets) and targets[i] == v else 0.0


def _columns(mapping, dtype):
    keys = np.array(sorted(mapping), np.int32)
    return keys, np.array([mapping[k] for k in keys], dtype)


def _patch(codes, values, columns):
    """Apply a sparse replacement column using sorted signed codes."""
    keys, replacements = columns
    if len(keys):
        pos = keys.searchsorted(codes)
        valid = np.flatnonzero(pos < len(keys))
        valid = valid[keys[pos[valid]] == codes[valid]]
        values[valid] = replacements[pos[valid]]
    return values


class CompositeGraphIndex(_Graph):
    """A compact overlay on a frozen CSR.

    Internally a promoted vertex keeps its original adjacency code. Translate
    to the current catalog's signed rows only at the frontier boundary. A
    promotion never has to visit or rewrite the incoming edges of a hub.
    """

    @property
    def n_docs(self):
        return self.base.n_docs

    def __init__(self, base, segment, delta, masked, space, changes, degrees):
        self.base = base
        self.delta_ids = delta.ids if delta else ()
        self.delta_rows = delta.id_to_row if delta else {}
        hidden = set(masked.tolist())
        self.latent_to_vertex = {}
        promoted = {}
        for row, name in enumerate(self.delta_ids):
            old = _base_code(base, name)
            if old is not None:
                promoted[old] = ~row
        self.redirects = _columns(promoted, np.int32)
        self.original = {v: k for k, v in promoted.items()}

        def physical(name):
            code = _base_code(base, name)
            if code is not None:
                return code
            row = self.delta_rows.get(name)
            if row is not None:
                return ~row
            return self.latent_to_vertex.setdefault(
                name, ~(len(self.delta_ids) + len(self.latent_to_vertex))
            )

        # Read old weights by binary search on the sorted CSR. Keep just the
        # changed pairs, including zeros which mask existing directions.
        out_edits, in_edits, overrides, counts = {}, {}, {}, {}
        for (source, target), weights in changes.items():
            u, v = physical(source), physical(target)
            for a, b, w in ((u, v, weights[0]), (v, u, weights[1])):
                old = _base_weight(base, a, b)
                if old != w:
                    overrides.setdefault(a, {})[b] = w
                    out_edits.setdefault(a, []).extend((-old, w))
                    in_edits.setdefault(b, []).extend((-old, w))
                    # Each pair is already coalesced. Count the transition
                    # once without scanning the full adjacency of a hub.
                    if a not in counts:
                        counts[a] = (
                            int(base.indptr[a + 1] - base.indptr[a]) if a >= 0 else 0
                        )
                    counts[a] += int(w > 0) - int(old > 0)

        def totals(column, edits):
            # Keep old and new weights separate. Computing (new - old) first
            # would lose a tiny replacement even with a float64 accumulator.
            return {
                i: math.fsum([column[i] if i >= 0 else 0.0, *parts])
                for i, parts in edits.items()
            }

        out = totals(base.w_out, out_edits)
        incoming = totals(base.w_in, in_edits)
        for code, (w_out, w_in) in degrees.items():
            out[code], incoming[code] = w_out, w_in
        self.latent_ids = tuple(self.latent_to_vertex)
        self.overrides = {u: _columns(row, np.float32) for u, row in overrides.items()}
        self.sources = np.fromiter(overrides, np.int32)
        self.out = _columns(out, np.float32)
        self.out_counts = _columns(counts, np.int32)
        self.incoming = _columns(incoming, np.float32)

        def incident(code):
            return (
                out.get(code, base.w_out[code] if code >= 0 else 0) > 0
                or incoming.get(code, base.w_in[code] if code >= 0 else 0) > 0
            )

        self.retired = {
            code
            for code in out.keys() | incoming.keys()
            if code >= self.n_docs and not incident(code)
        }
        self.latent_count = (
            len(base.latent_ids)
            - len(self.retired | {k for k in promoted if k >= self.n_docs})
            + sum(incident(code) for code in self.latent_to_vertex.values())
        )
        self.latent_to_vertex = {
            name: code for name, code in self.latent_to_vertex.items() if incident(code)
        }
        self.members = np.array(
            [incident(self.original.get(~i, ~i)) for i in range(len(self.delta_ids))],
            bool,
        )
        if delta and space in delta.graph_rows:
            self.members[delta.graph_rows[space]] = True
        self.doc_count = base.doc_count + int(self.members.sum())
        self.public_count = base.public_count + (
            int(np.count_nonzero(delta.public_mask & self.members)) if delta else 0
        )
        self.changed_members = {}
        declarations = segment.graph_rows.get(space)
        for code in hidden | out.keys() | incoming.keys():
            if not 0 <= code < self.n_docs:
                continue
            member = incident(code)
            if not member and declarations is not None:
                i = declarations.searchsorted(code)
                member = i < len(declarations) and declarations[i] == code
            member = bool(member and code not in hidden)
            if member != base.has_doc_row(code):
                step = 1 if member else -1
                self.doc_count += step
                if segment.public_mask[code]:
                    self.public_count += step
                self.changed_members[code] = member
        self.membership = _columns(self.changed_members, bool)

    def has_doc_row(self, code):
        if code < 0:
            return self.members[~code]
        return self.changed_members.get(code, self.base.has_doc_row(code))

    def vertex(self, name):
        row = self.delta_rows.get(name)
        if row is not None:
            return ~row if self.members[row] else None
        code = _base_code(self.base, name)
        if code is None:
            return self.latent_to_vertex.get(name)
        if code < self.n_docs:
            return code if self.has_doc_row(code) else None
        return None if code in self.retired else code

    def identifier(self, code):
        if code >= 0:
            return self.base.identifier(code)
        row = ~code
        if row < len(self.delta_ids):
            return self.delta_ids[row]
        return self.latent_ids[row - len(self.delta_ids)]

    def documents(self, codes):
        return codes[(codes >= -len(self.delta_ids)) & (codes < self.n_docs)]

    def matching(self, rows):
        if not self.changed_members and not self.delta_ids:
            return self.base.matching(rows)
        added = rows < 0
        present = np.ones(len(rows), bool)
        if self.base.doc_to_pos is not None:
            present[~added] = self.base.doc_to_pos[rows[~added]] >= 0
        present[added] = self.members[~rows[added]]
        return np.flatnonzero(_patch(rows, present, self.membership))

    def _physical(self, codes):
        if not self.original:
            return codes
        result = codes.copy()
        for i in np.flatnonzero(codes < 0):
            result[i] = self.original.get(codes[i], codes[i])
        return result

    def _degree(self, codes, base, overlay):
        codes = self._physical(codes)
        present = codes >= 0
        result = np.zeros(len(codes), np.float32)
        result[present] = base[codes[present]]
        return _patch(codes, result, overlay)

    def in_degree(self, codes):
        return self._degree(codes, self.base.w_in, self.incoming)

    def out_degree(self, codes):
        return self._degree(codes, self.base.w_out, self.out)

    def out_count(self, codes):
        physical = self._physical(codes)
        present = physical >= 0
        result = np.zeros(len(codes), np.int32)
        result[present] = self.base.out_count(physical[present])
        return _patch(physical, result, self.out_counts)

    def _neighbors(self, code):
        replacement = self.overrides.get(code)
        if replacement is None:
            if code >= 0:
                return self.base.neighbors(code)
            return np.empty(0, np.int32), np.empty(0, np.float32)
        keys, values = replacement
        live = values > 0
        if code < 0:
            return keys[live], values[live]
        targets, weights = self.base.neighbors(code)
        keep = ~np.isin(targets, keys, assume_unique=True)
        return (
            np.concatenate((targets[keep], keys[live])),
            np.concatenate((weights[keep], values[live])),
        )

    def neighbors(self, code):
        targets, weights = self._neighbors(self.original.get(code, code))
        if self.original:
            targets = _patch(targets, targets.copy(), self.redirects)
        return targets, weights

    def expand(self, codes):
        physical = self._physical(codes)
        changed = np.isin(physical, self.sources, assume_unique=True)
        if changed.any():
            slots = np.flatnonzero(~changed).astype(np.int32)
            parents, targets, weights = self.base.expand(physical[slots])
            parts = [(slots[parents], targets, weights)]
            for i in np.flatnonzero(changed):
                adj, w = self._neighbors(physical[i])
                parts.append((np.full(len(adj), i, np.int32), adj, w))
            parents, targets, weights = (
                np.concatenate(group) for group in zip(*parts, strict=True)
            )
        else:
            parents, targets, weights = self.base.expand(physical)
        if self.original:
            targets = _patch(targets, targets.copy(), self.redirects)
        return parents, targets, weights


@dataclass(frozen=True, slots=True)
class GraphState:
    """Retain current pair overrides by ID across renumbering of the small delta."""

    base: dict
    indexes: dict
    changes: dict
    count: int = 0
    degrees: dict | None = None


def _live_pair(db, app, space, u, v):
    # Include parallel relations and reverse contributions, even when just one
    # of them changed. A withdrawal masks both directions until republication.
    forward = reverse = 0.0
    for source, weight, back in db.execute(
        """SELECT source_id,weight,reverse_weight FROM graph_edges
           WHERE app=?1 AND space=?2 AND alive=1
           AND (source_id,target_id) IN ((?3,?4),(?4,?3))
           AND NOT EXISTS (SELECT 1 FROM documents WHERE app=?1
                           AND id IN (?3,?4) AND body IS NULL)""",
        (app, space, u, v),
    ):
        if source == u:
            forward += weight
            reverse += back
        else:
            forward += back
            reverse += weight
    return forward, reverse


def _live_degrees(db, app, space, key, dtype):
    """Recover a rounded endpoint from the current coalesced incident weights."""
    neighbors = {}
    # Separate indexed reads. Combining the endpoints with OR can cause
    # SQLite to scan the entire space for each changed vertex.
    for endpoint in ("source_id", "target_id"):
        for u, v, w, rw in db.execute(
            f"""SELECT source_id,target_id,weight,reverse_weight FROM graph_edges g
                WHERE app=?1 AND space=?2 AND alive=1 AND {endpoint}=?3
                AND NOT EXISTS (SELECT 1 FROM documents WHERE app=?1
                                AND id IN (g.source_id,g.target_id) AND body IS NULL)""",
            (app, space, key),
        ):
            if v == key:
                v, w, rw = u, rw, w
            pair = neighbors.setdefault(v, [0.0, 0.0])
            pair[0] += w
            pair[1] += rw
    if not neighbors:
        return 0.0, 0.0
    values = _quantize(list(neighbors.values()), dtype)
    return tuple(values.sum(axis=0, dtype=np.float64))


def advance(db, app, cached, generation, changed, masked, delta):
    """Replay only new journal entries, carrying the previous overlay by value."""
    state = cached.graph_state
    segment = cached.base
    limit = max(2048, sum(len(idx.targets) for idx in state.base.values()) // 20)
    count = state.count
    pairs = set()
    for space, u, v in db.execute(
        """SELECT space,source_id,target_id FROM graph_changes
           WHERE app=? AND generation>? AND generation<=?""",
        (app, cached.generation, generation),
    ):
        count += 1
        if count > limit:
            return None
        pairs.add((space, min(u, v), max(u, v)))

    for doc in changed:
        if (
            delta
            and doc in delta.id_to_row
            and (
                doc in cached.docs
                or any(idx.vertex(doc) is not None for idx in cached.graphs.values())
            )
        ):
            # Already live or a latent promotion. Neither changes connectivity.
            continue
        # A tombstone or restoration also masks/unmasks unchanged standalone edges.
        for key in ("source_id", "target_id"):
            for space, u, v in db.execute(
                f"""SELECT space,source_id,target_id FROM graph_edges
                    WHERE app=? AND {key}=? AND alive=1""",
                (app, doc),
            ):
                pairs.add((space, min(u, v), max(u, v)))
                if len(pairs) > limit:
                    return None

    changes = {space: rows.copy() for space, rows in state.changes.items()}
    degrees = {space: rows.copy() for space, rows in (state.degrees or {}).items()}
    if pairs:
        keys = sorted(pairs)
        values = _quantize(
            [_live_pair(db, app, *key) for key in keys], segment.vector_dtype
        )
        for (space, u, v), (w, rw) in zip(keys, values.tolist(), strict=True):
            changes.setdefault(space, {})[u, v] = w, rw
        for space, name in {(s, key) for s, u, v in keys for key in (u, v)}:
            base = state.base.get(space)
            if base is None or not base.rounded:
                continue
            code = _base_code(base, name)
            if code is not None and base.rounded[code // 8] & (1 << (code % 8)):
                degrees.setdefault(space, {})[code] = _live_degrees(
                    db, app, space, name, segment.vector_dtype
                )
    if sum(map(len, changes.values())) > limit:
        return None

    spaces = state.base.keys() | changes.keys()
    if delta:
        spaces.update(delta.graph_rows)
    indexes = {}
    for space in sorted(spaces):
        base = state.base.get(space) or _empty(segment)
        index = CompositeGraphIndex(
            base,
            segment,
            delta,
            masked,
            space,
            changes.get(space, {}),
            degrees.get(space, {}),
        )
        if index.doc_count or index.latent_count:
            indexes[space] = index
    return GraphState(state.base, indexes, changes, count, degrees)
