"""Independent space retrieval. All candidate indices refer to eligible rows only."""

import os
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, fields
from math import isqrt

import numpy as np

from . import graph_walk, vectors
from .graph import CompositeGraphIndex, GraphIndex

TILE = 8192
DEFAULT_IVF_MIN_DOCS = 150_000
_TLS = threading.local()
_POOL_LOCK = threading.Lock()
_SCORE_POOL: ThreadPoolExecutor | None = None
_MAX_HELPERS = max(0, min(6, os.cpu_count() or 1) - 1)
_FREE_HELPERS = _MAX_HELPERS


def run_background(fn: Callable[..., object], *args: object) -> Future:
    """Run one background task while accounting for its CPU core in _FREE_HELPERS."""
    global _SCORE_POOL, _FREE_HELPERS
    if _MAX_HELPERS <= 0:
        fut: Future = Future()
        fut.set_result(fn(*args))
        return fut
    with _POOL_LOCK:
        claimed = 1 if _FREE_HELPERS > 0 else 0
        _FREE_HELPERS -= claimed
        if _SCORE_POOL is None:
            _SCORE_POOL = ThreadPoolExecutor(
                max_workers=_MAX_HELPERS + 1, thread_name_prefix="tiny-rec-score"
            )
        pool = _SCORE_POOL

    def task():
        global _FREE_HELPERS
        try:
            return fn(*args)
        finally:
            if claimed:
                with _POOL_LOCK:
                    _FREE_HELPERS += claimed

    return pool.submit(task)
def _dense_capacity(width: int, count: int) -> int:
    # Keep the gather buffer small. Single-query BLAS needs a larger tile
    # to preserve the reduction order for wide vectors.
    buffer_bytes = (12 if count == 1 else 3) << 20
    return min(TILE, max(1, buffer_bytes // (4 * width)))


def _run_parallel(
    n: int, align: int, want_workers: int, fn: Callable[[int, int], None]
) -> None:
    global _SCORE_POOL, _FREE_HELPERS
    num_blocks = (n + align - 1) // align
    want_helpers = min(max(0, min(want_workers, num_blocks) - 1), _MAX_HELPERS)
    if want_helpers <= 0:
        fn(0, n)
        return
    with _POOL_LOCK:
        claimed = min(want_helpers, _FREE_HELPERS)
        if claimed <= 0:
            fn(0, n)
            return
        _FREE_HELPERS -= claimed
        if _SCORE_POOL is None:
            _SCORE_POOL = ThreadPoolExecutor(
                max_workers=_MAX_HELPERS, thread_name_prefix="tiny-rec-score"
            )
        pool = _SCORE_POOL
    try:
        workers = 1 + claimed
        base_blocks, extra = divmod(num_blocks, workers)
        ranges = []
        cursor = 0
        for w in range(workers):
            stop = min(n, cursor + (base_blocks + (1 if w < extra else 0)) * align)
            if stop > cursor:
                ranges.append((cursor, stop))
                cursor = stop
        jobs = [pool.submit(fn, first, last) for first, last in ranges[:-1]]
        try:
            if ranges:
                fn(*ranges[-1])
        finally:
            for job in jobs:
                job.result()
    finally:
        with _POOL_LOCK:
            _FREE_HELPERS += claimed


@dataclass(slots=True)
class _Bridges:
    """Resolve only shortlisted explanations, keeping the propagation numeric."""

    graph: GraphIndex | CompositeGraphIndex
    positions: np.ndarray
    codes: np.ndarray

    def __getitem__(self, pos):
        i = np.searchsorted(self.positions, pos)
        if i < len(self.codes) and self.positions[i] == pos:
            return self.graph.identifier(int(self.codes[i]))
        return None


@dataclass
class Signal:
    kind: str
    indices: np.ndarray
    raw: np.ndarray
    similarity: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    skipped: np.ndarray | None = None
    probe_units: tuple[np.ndarray, np.ndarray] | None = None
    _zero_neg: bool = False
    via: _Bridges | None = None
    # Sparse graph values omit measured zeros. An integer denotes the full
    # eligible sequence, without allocating a catalog-sized row vector.
    members: int | np.ndarray | None = None

    @property
    def member_count(self) -> int:
        if self.members is None:
            return len(self.indices)
        return self.members if isinstance(self.members, int) else len(self.members)

    @property
    def member_rows(self):
        if self.members is None:
            return self.indices
        return slice(None) if isinstance(self.members, int) else self.members

    @property
    def score(self):
        return self.positive.copy() if self._zero_neg else self.positive + self.negative


class _SpaceIndex:
    """doc_rows lists members in segment order, or None for full coverage.

    doc_to_pos maps a segment row to a physical position. Even a full
    space needs that map when IVF reorders its vectors.
    """

    __slots__ = ()
    doc_rows: np.ndarray | None
    doc_to_pos: np.ndarray | None

    def pos_of(self, doc_row: int) -> int:
        return doc_row if self.doc_to_pos is None else int(self.doc_to_pos[doc_row])

    def has_doc_row(self, doc_row: int) -> bool:
        return self.pos_of(doc_row) >= 0


def _restore(matrix, inv_norms, key):
    rows = matrix[key]
    if inv_norms is not None:
        rows = rows.astype(np.float32) * inv_norms[key, None]
    elif rows.ndim == 2 or rows.ctypes.data % 16:
        # Keep queries independent of the index. BLAS can take a different
        # reduction path for aliased MaxSim operands or unaligned centers.
        rows = rows.copy()
    return rows


@dataclass(slots=True, frozen=True)
class SphericalIVF:
    """Contiguous cluster ranges in the index's sole dense matrix."""

    centroids: np.ndarray
    list_indptr: np.ndarray
    pos_to_doc_row: np.ndarray
    sketch_pos: np.ndarray
    ivf_min_docs: int = DEFAULT_IVF_MIN_DOCS


@dataclass(slots=True)
class DenseIndex(_SpaceIndex):
    kind = "dense"
    ids: tuple[str, ...] | None
    matrix: np.ndarray
    starts: np.ndarray | None
    ends: np.ndarray | None = None
    inv_norms: np.ndarray | None = None
    centers: np.ndarray | None = None
    center_inv_norms: np.ndarray | None = None
    doc_rows: np.ndarray | None = None
    doc_to_pos: np.ndarray | None = None
    ivf: SphericalIVF | None = None

    def __post_init__(self):
        # Also support legacy DenseIndex(ids, matrix, starts) callers.
        if self.starts is None:
            self.centers = self.matrix
            self.center_inv_norms = self.inv_norms
        elif self.ends is None:
            self.ends = np.append(self.starts[1:], len(self.matrix))

    @property
    def doc_count(self):
        return len(self.matrix) if self.starts is None else len(self.starts)

    def get_block(self, pos):
        if self.starts is None:
            return vectors.Block(self.kind, [self.get_center(pos)])
        assert self.ends is not None
        rows = _restore(
            self.matrix, self.inv_norms, slice(self.starts[pos], self.ends[pos])
        )
        return vectors.Block(self.kind, list(rows))

    def get_center(self, pos):
        if self.centers is None:
            return vectors.center(self.get_block(pos))
        return _restore(self.centers, self.center_inv_norms, pos)


@dataclass(slots=True)
class MultivectorIndex(_SpaceIndex):
    kind = "multivector"
    doc_rows: np.ndarray | None
    doc_to_pos: np.ndarray | None
    part_indptr: np.ndarray
    row_indptr: np.ndarray
    tokens: np.ndarray
    token_inv_norms: np.ndarray | None
    uniform_length: int
    centers: np.ndarray
    center_inv_norms: np.ndarray | None
    ids: tuple[str, ...] | None = None

    @property
    def doc_count(self):
        return len(self.centers)

    def get_block(self, pos):
        rows = [
            _restore(
                self.tokens, self.token_inv_norms, slice(*self.row_indptr[p : p + 2])
            )
            for p in range(*self.part_indptr[pos : pos + 2])
        ]
        return vectors.Block(self.kind, rows)

    def get_center(self, pos):
        return _restore(self.centers, self.center_inv_norms, pos)


def _sparse_row(indices, values):
    return dict(zip(indices.tolist(), values.tolist(), strict=True))


@dataclass(slots=True)
class SparseIndex(_SpaceIndex):
    kind = "sparse"
    doc_rows: np.ndarray | None
    doc_to_pos: np.ndarray | None
    part_indptr: np.ndarray
    nnz_indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    single_center_inv_norm: np.ndarray
    multi_centers: dict[int, tuple[np.ndarray, np.ndarray]]
    unique_terms: np.ndarray
    post_indptr: np.ndarray
    post_part_id: np.ndarray
    post_values: np.ndarray
    part_to_pos: np.ndarray
    ids: tuple[str, ...] | None = None

    @property
    def doc_count(self):
        return len(self.part_indptr) - 1

    def get_block(self, pos):
        rows = []
        for p in range(*self.part_indptr[pos : pos + 2]):
            s = slice(*self.nnz_indptr[p : p + 2])
            rows.append(_sparse_row(self.indices[s], self.values[s]))
        return vectors.Block(self.kind, rows)

    def get_center(self, pos):
        if pos in self.multi_centers:
            return _sparse_row(*self.multi_centers[pos])
        p = self.part_indptr[pos]
        s = slice(*self.nnz_indptr[p : p + 2])
        scale = self.single_center_inv_norm[pos]
        if not scale:  # Tiny valid weights can have a reciprocal outside float32.
            return vectors.center(self.get_block(pos))
        return _sparse_row(self.indices[s], self.values[s] * scale)

    def compute_centers(self, start, stop):
        # Carried delta rows already have their normalized centers.
        counts = np.diff(self.part_indptr[start : stop + 1])
        singles = np.flatnonzero(counts == 1) + start
        first, last = self.part_indptr[start], self.part_indptr[stop]
        offsets = self.nnz_indptr[first : last + 1]
        # Square in float64 since sparse weights need not be normalized.
        squares = np.square(self.values[offsets[0] : offsets[-1]], dtype=np.float64)
        norms = np.add.reduceat(squares, offsets[:-1] - offsets[0])
        scales = 1 / np.sqrt(norms[self.part_indptr[singles] - first])
        scales[scales > np.finfo(np.float32).max] = 0
        self.single_center_inv_norm[singles] = scales
        for pos in np.flatnonzero(counts > 1) + start:
            center = vectors.center(self.get_block(pos))
            terms = np.asarray(sorted(center), dtype="<i8")
            weights = np.asarray([center[t] for t in terms], dtype="<f4")
            terms.flags.writeable = weights.flags.writeable = False
            self.multi_centers[int(pos)] = terms, weights

    def build_postings(self):
        # Stable sort preserves ascending part order within each term's postings.
        order = self.indices.argsort(kind="stable")
        sorted_terms = self.indices[order]
        starts = np.flatnonzero(sorted_terms[1:] != sorted_terms[:-1]) + 1
        self.post_indptr = np.r_[0, starts, len(order)].astype(np.int64, copy=False)
        self.unique_terms = sorted_terms[self.post_indptr[:-1]]
        del sorted_terms, starts
        parts = np.repeat(
            np.arange(len(self.part_to_pos), dtype=np.int32), np.diff(self.nnz_indptr)
        )
        self.post_part_id = parts[order]
        self.post_values = self.values[order]


Index = DenseIndex | SparseIndex | MultivectorIndex


@dataclass(slots=True)
class SpaceSize:
    kind: str
    width: int
    docs: int = 0
    parts: int = 0
    entries: int = 0
    uniform_length: int = 0

    def _observe_length(self, length):
        if not self.docs:
            self.uniform_length = length
        elif length != self.uniform_length:
            self.uniform_length = 0

    def count(self, lengths):
        if self.kind == "multivector":
            self._observe_length(lengths[0] if len(lengths) == 1 else 0)
        self.docs += 1
        self.parts += len(lengths)
        self.entries += sum(lengths)

    def count_from(self, index: Index, positions: np.ndarray):
        """Size surviving rows from offsets alone, including newly uniform subsets."""
        n = len(positions)
        if not n:
            return
        if isinstance(index, DenseIndex):
            parts = n
            if index.starts is not None:
                assert index.ends is not None
                parts = int((index.ends[positions] - index.starts[positions]).sum())
            entries = parts
        else:
            start = index.part_indptr[positions]
            stop = index.part_indptr[positions + 1]
            parts = int((stop - start).sum())
            if isinstance(index, MultivectorIndex):
                lengths = index.row_indptr[stop] - index.row_indptr[start]
                uniform = parts == n and np.all(lengths == lengths[0])
                self._observe_length(int(lengths[0]) if uniform else 0)
            else:
                lengths = index.nnz_indptr[stop] - index.nnz_indptr[start]
            entries = int(lengths.sum())
        self.docs += n
        self.parts += parts
        self.entries += entries

    def allocate(self, n, dtype, ids) -> Index:
        m, p, k = self.docs, self.parts, self.entries
        partial = m != n
        doc_rows = np.empty(m, np.int32) if partial else None
        doc_to_pos = np.full(n, -1, np.int32) if partial else None
        if partial:
            ids = None
        if self.kind == "sparse":
            return SparseIndex(
                doc_rows,
                doc_to_pos,
                part_indptr=np.zeros(m + 1, np.int32),
                nnz_indptr=np.zeros(p + 1, np.int64),
                indices=np.empty(k, "<i8"),
                values=np.empty(k, "<f4"),
                single_center_inv_norm=np.zeros(m, "<f4"),
                multi_centers={},
                unique_terms=np.empty(0, np.int64),
                post_indptr=np.empty(0, np.int64),
                post_part_id=np.empty(0, np.int32),
                post_values=np.empty(0, "<f4"),
                part_to_pos=np.empty(p, np.int32),
                ids=ids,
            )

        def norms(count):
            return np.empty(count, "<f4") if dtype == "float16" else None

        centers = np.empty((m, self.width), dtype)
        center_norms = norms(m)
        if self.kind == "multivector":
            return MultivectorIndex(
                doc_rows,
                doc_to_pos,
                part_indptr=np.zeros(m + 1, np.int32),
                row_indptr=np.zeros(p + 1, np.int64),
                tokens=np.empty((k, self.width), dtype),
                token_inv_norms=norms(k),
                uniform_length=self.uniform_length,
                centers=centers,
                center_inv_norms=center_norms,
                ids=ids,
            )
        return DenseIndex(
            ids,
            centers if m == p else np.empty((p, self.width), dtype),
            starts=None if m == p else np.empty(m, np.int32),
            ends=None if m == p else np.empty(m, np.int32),
            inv_norms=center_norms if m == p else norms(p),
            centers=centers,
            center_inv_norms=center_norms,
            doc_rows=doc_rows,
            doc_to_pos=doc_to_pos,
        )


def _calibrate(matrix, inv_norms, start, stop):
    """Correct each quantized row's radial error with bounded scratch space."""
    if inv_norms is None:
        return
    step = max(1, 262144 // matrix.shape[1])
    for i in range(start, stop, step):
        span = slice(i, min(i + step, stop))
        tile = matrix[span].astype(np.float32)
        inv_norms[span] = 1 / np.sqrt(
            np.einsum("ij,ij->i", tile, tile, dtype=np.float64)
        )


def _assign_centroids(matrix, centroids, inv_norms=None):
    labels = np.empty(len(matrix), np.int32)
    for start in range(0, len(matrix), TILE):
        span = slice(start, start + TILE)
        rows = matrix[span].astype(np.float32, copy=inv_norms is not None)
        if inv_norms is not None:
            rows *= inv_norms[span, None]
        labels[span] = (rows @ centroids.T).argmax(axis=1)
    return labels


def _train_centroids(matrix, inv_norms):
    count = len(matrix)
    k = min(count, 2048, max(32, isqrt(count)))
    n = min(count, max(TILE, 32 * k))
    sample = np.linspace(0, count - 1, n, dtype=np.int32)
    train = np.empty((n, matrix.shape[1]), np.float32)
    for start in range(0, n, TILE):
        span = slice(start, start + TILE)
        train[span] = matrix[sample[span]]
        if inv_norms is not None:
            train[span] *= inv_norms[sample[span], None]

    rng = np.random.default_rng(17)
    centroids = train[rng.choice(n, k, replace=False)]
    previous = None
    for _ in range(12):
        labels = _assign_centroids(train, centroids)
        if previous is not None and np.array_equal(labels, previous):
            break
        previous = labels
        # Reduce contiguous rows in sample order. This avoids the cost of
        # scattering each coordinate separately into a dense sum matrix.
        order = np.argsort(labels, kind="stable")
        bounds = np.cumsum(np.bincount(labels, minlength=k))
        sums = np.empty_like(centroids)
        first = 0
        for j, stop in enumerate(bounds):
            sums[j] = train[order[first:stop]].sum(axis=0)
            first = stop
        norms = np.linalg.norm(sums, axis=1)
        valid = norms > 1e-12
        # Empty or cancelling clusters retain their previous unit vector.
        centroids[valid] = sums[valid] / norms[valid, None]
    return centroids


def _permute_dense_rows(matrix, order):
    """Apply matrix[:] = matrix[order] with bounded vector scratch space."""
    if np.all(order[1:] > order[:-1]):
        return
    count = len(order)
    source = order.copy()
    target = np.empty_like(order)
    target[source] = np.arange(count, dtype=np.int32)
    step = min(TILE, max(1, (8 << 20) // matrix.strides[0]))
    for start in range(0, count, step):
        stop = min(count, start + step)
        take = source[start:stop]
        tile = matrix[take]
        # Any overwritten row needed later can occupy a slot freed by this
        # tile. Update both directions only for those relocated rows.
        holes = take[take >= stop]
        displaced = start + np.flatnonzero(target[start:stop] >= stop)
        matrix[holes] = matrix[displaced]
        target[holes] = target[displaced]
        source[target[holes]] = holes
        matrix[start:stop] = tile
        del tile


def _build_spherical_ivf(
    matrix, inv_norms, doc_rows, n_segment_docs, *, ivf_min_docs=DEFAULT_IVF_MIN_DOCS
):
    """Group a single-part dense space by centroid before freezing the segment."""
    centroids = _train_centroids(matrix, inv_norms)
    labels = _assign_centroids(matrix, centroids, inv_norms)
    pointers = np.zeros(len(centroids) + 1, np.int32)
    np.cumsum(np.bincount(labels, minlength=len(centroids)), out=pointers[1:])
    order = np.argsort(labels, kind="stable").astype(np.int32)
    del labels
    _permute_dense_rows(matrix, order)
    if inv_norms is not None:
        inv_norms[:] = inv_norms[order]

    # Keep the cone sample uniform in the original space's document order,
    # including for a partial space whose segment row numbers have gaps.
    m = len(matrix)
    pos_to_doc_row = order if doc_rows is None else doc_rows[order]
    doc_to_pos = np.full(n_segment_docs, -1, np.int32)
    doc_to_pos[pos_to_doc_row] = np.arange(m, dtype=np.int32)
    sketch = np.linspace(0, m - 1, min(m, 4096), dtype=np.int32)
    sketch_pos = doc_to_pos[sketch if doc_rows is None else doc_rows[sketch]]
    for array in (centroids, pointers, pos_to_doc_row, sketch_pos):
        array.flags.writeable = False
    return SphericalIVF(
        centroids, pointers, pos_to_doc_row, sketch_pos, ivf_min_docs
    ), doc_to_pos


def _copy_offsets(source, target, rows, dest):
    """Rebase a contiguous range of CSR offsets and return its child slices."""
    start, stop = int(source[rows.start]), int(source[rows.stop])
    offset = int(target[dest.start])
    target[dest.start + 1 : dest.stop + 1] = source[rows.start + 1 : rows.stop + 1] + (
        offset - start
    )
    return slice(start, stop), slice(offset, offset + stop - start)


@dataclass(slots=True)
class IndexBuilder:
    """Fill one space in segment order without retaining borrowed SQLite buffers."""

    index: Index
    pos: int = 0
    part: int = 0
    entry: int = 0
    _calibrated: tuple[int, int, int] = (0, 0, 0)

    def append(self, doc_row, rows):
        index = self.index
        m, p, k = self.pos, self.part, self.entry
        end = p + len(rows)
        if index.doc_rows is not None:
            assert index.doc_to_pos is not None
            index.doc_rows[m] = doc_row
            index.doc_to_pos[doc_row] = m
        if isinstance(index, DenseIndex):
            index.matrix[p:end] = rows
            if index.starts is not None:
                assert index.ends is not None and index.centers is not None
                index.starts[m], index.ends[m] = p, end
                index.centers[m] = vectors.center(vectors.Block(index.kind, list(rows)))
        elif isinstance(index, MultivectorIndex):
            index.part_indptr[m + 1] = end
            for i, tokens in enumerate(rows, p):
                index.tokens[k : k + len(tokens)] = tokens
                k += len(tokens)
                index.row_indptr[i + 1] = k
            index.centers[m] = vectors.center(vectors.Block(index.kind, rows))
        else:
            index.part_indptr[m + 1] = end
            index.part_to_pos[p:end] = m
            for i, (terms, weights) in enumerate(rows, p):
                index.indices[k : k + len(terms)] = terms
                index.values[k : k + len(terms)] = weights
                k += len(terms)
                index.nnz_indptr[i + 1] = k
        self.pos, self.part, self.entry = m + 1, end, k

    def _calibrate_pending(self):
        """Process only newly appended rows, never re-quantize carried vectors."""
        m, p, k = self._calibrated
        if m == self.pos:
            return
        index = self.index
        if isinstance(index, SparseIndex):
            index.compute_centers(m, self.pos)
        else:
            _calibrate(index.centers, index.center_inv_norms, m, self.pos)
            if isinstance(index, MultivectorIndex):
                _calibrate(index.tokens, index.token_inv_norms, k, self.entry)
            elif index.starts is not None:
                _calibrate(index.matrix, index.inv_norms, p, self.part)

    def copy_from(self, source: Index, positions: np.ndarray, doc_rows: np.ndarray):
        """Append sorted positions from a previous delta directly into the new one."""
        if not len(positions):
            return
        self._calibrate_pending()
        index = self.index
        if index.doc_rows is not None:
            assert index.doc_to_pos is not None
            end = self.pos + len(positions)
            index.doc_rows[self.pos : end] = doc_rows
            index.doc_to_pos[doc_rows] = np.arange(self.pos, end, dtype=np.int32)
        # Break only at gaps so even long token matrices copy without gather buffers.
        start = int(positions[0])
        for gap in np.flatnonzero(np.diff(positions) != 1):
            self._copy_run(source, slice(start, int(positions[gap]) + 1))
            start = int(positions[gap + 1])
        self._copy_run(source, slice(start, int(positions[-1]) + 1))
        self._calibrated = self.pos, self.part, self.entry

    def _copy_run(self, source, rows):
        index = self.index
        dest = slice(self.pos, self.pos + rows.stop - rows.start)
        if isinstance(index, DenseIndex):
            parts = rows
            if source.starts is not None:
                parts = slice(
                    int(source.starts[rows.start]), int(source.ends[rows.stop - 1])
                )
            out = slice(self.part, self.part + parts.stop - parts.start)
            index.matrix[out] = source.matrix[parts]
            if index.inv_norms is not None:
                index.inv_norms[out] = source.inv_norms[parts]
            if index.starts is not None:
                assert index.ends is not None
                if source.starts is None:
                    index.starts[dest] = np.arange(out.start, out.stop)
                    index.ends[dest] = index.starts[dest] + 1
                else:
                    shift = out.start - parts.start
                    index.starts[dest] = source.starts[rows] + shift
                    index.ends[dest] = source.ends[rows] + shift
        else:
            parts, out = _copy_offsets(
                source.part_indptr, index.part_indptr, rows, dest
            )
            if isinstance(index, MultivectorIndex):
                data, target = _copy_offsets(
                    source.row_indptr, index.row_indptr, parts, out
                )
                index.tokens[target] = source.tokens[data]
                if index.token_inv_norms is not None:
                    index.token_inv_norms[target] = source.token_inv_norms[data]
            else:
                data, target = _copy_offsets(
                    source.nnz_indptr, index.nnz_indptr, parts, out
                )
                index.indices[target] = source.indices[data]
                index.values[target] = source.values[data]
                index.part_to_pos[out] = source.part_to_pos[parts] + (
                    dest.start - rows.start
                )
                index.single_center_inv_norm[dest] = source.single_center_inv_norm[rows]
                if source.multi_centers:
                    counts = np.diff(source.part_indptr[rows.start : rows.stop + 1])
                    for i in np.flatnonzero(counts > 1):
                        index.multi_centers[dest.start + int(i)] = source.multi_centers[
                            rows.start + i
                        ]
            self.entry = target.stop
        if isinstance(index, MultivectorIndex) or (
            isinstance(index, DenseIndex) and index.starts is not None
        ):
            assert index.centers is not None
            index.centers[dest] = source.centers[rows]
            if index.center_inv_norms is not None:
                index.center_inv_norms[dest] = source.center_inv_norms[rows]
        self.pos, self.part = dest.stop, out.stop

    def finish(self, *, ivf_min_docs: int | None = None):
        index = self.index
        if self.pos != index.doc_count:
            raise ValueError("Inconsistent catalog size")
        self._calibrate_pending()
        if isinstance(index, SparseIndex):
            index.build_postings()
        elif (
            isinstance(index, DenseIndex)
            and index.starts is None
            and ivf_min_docs is not None
            and self.pos >= ivf_min_docs
        ):
            n = self.pos if index.doc_to_pos is None else len(index.doc_to_pos)
            index.ivf, index.doc_to_pos = _build_spherical_ivf(
                index.matrix,
                index.inv_norms,
                index.doc_rows,
                n,
                ivf_min_docs=ivf_min_docs,
            )
        for field in fields(index):
            array = getattr(index, field.name)
            if isinstance(array, np.ndarray):
                array.flags.writeable = False
        return index


def build_indexes(
    docs, spaces, *, vector_dtype="float32", ivf_min_docs=DEFAULT_IVF_MIN_DOCS
):
    """Build the same indexes from standalone, already-decoded document dicts."""
    if vector_dtype not in ("float16", "float32"):
        raise ValueError("vector_dtype must be 'float16' or 'float32'")
    sizes = {}
    ids = tuple(d["id"] for d in docs.values())
    for doc in docs.values():
        for space, block in doc["blocks"].items():
            lengths = [1 if block.kind == "dense" else len(r) for r in block.rows]
            if space not in sizes:
                sizes[space] = SpaceSize(*spaces[space])
            sizes[space].count(lengths)
    builders = {
        space: IndexBuilder(size.allocate(len(ids), vector_dtype, ids))
        for space, size in sizes.items()
    }
    for row, doc in enumerate(docs.values()):
        for space, block in doc["blocks"].items():
            rows = block.rows
            if block.kind == "sparse":
                rows = []
                for values in block.rows:
                    terms = sorted(values)
                    rows.append((terms, [values[t] for t in terms]))
            builders[space].append(row, rows)
    indexes = {
        space: builder.finish(ivf_min_docs=ivf_min_docs)
        for space, builder in builders.items()
    }
    for index in indexes.values():
        if index.doc_rows is not None:
            index.ids = tuple(ids[i] for i in index.doc_rows)
    return indexes


@dataclass(slots=True, frozen=True)
class CompositeSpaceIndex:
    """Rows >= 0 address the base, ~row addresses the delta."""

    base: Index | None
    base_alive: np.ndarray
    delta: Index | None
    merged_rows: Callable[[], np.ndarray]

    @property
    def kind(self):
        source = self.base or self.delta
        assert source is not None
        return source.kind

    @property
    def doc_count(self):
        n = self.delta.doc_count if self.delta is not None else 0
        if self.base is not None:
            rows = self.base.doc_rows
            n += np.count_nonzero(
                self.base_alive if rows is None else self.base_alive[rows]
            )
        return n

    def groups(self, rows):
        """Yield (physical index, output slots, local positions) for live rows."""
        in_delta = rows < 0
        for source, mask in ((self.base, ~in_delta), (self.delta, in_delta)):
            if source is None:
                continue
            out = np.flatnonzero(mask).astype(np.int32)
            pos = rows[out]
            if source is self.base:
                live = self.base_alive[pos]
                if not live.all():
                    out, pos = out[live], pos[live]
            else:
                pos = ~pos
            if source.doc_to_pos is not None:
                pos = source.doc_to_pos[pos]
                present = pos >= 0
                out, pos = out[present], pos[present]
            if len(pos):
                yield source, out, pos

    def matching(self, rows):
        present = np.zeros(len(rows), dtype=bool)
        for _, out, _ in self.groups(rows):
            present[out] = True
        return np.flatnonzero(present).astype(np.int32)

    @property
    def matrix(self):
        """Materialize the live dense matrix only for explicit inspection."""
        if self.kind != "dense":
            raise AttributeError("matrix is only available for dense indexes")
        all_rows = self.merged_rows()
        groups = tuple(self.groups(all_rows[self.matching(all_rows)]))
        if groups:
            matrices = [idx.matrix for idx, _, _ in groups]
            count = sum(
                len(pos)
                if idx.starts is None
                else int((idx.ends[pos] - idx.starts[pos]).sum())
                for idx, _, pos in groups
            )
            matrix = np.empty((count, matrices[0].shape[1]), matrices[0].dtype)
            start = 0
            for rows, _ in _dense_tiles(groups, matrices, TILE):
                cuts = np.flatnonzero(np.diff(rows) != 1) + 1
                _gather_into(matrix[start : start + len(rows)], matrices, rows, cuts)
                start += len(rows)
        else:
            source = self.base or self.delta
            assert isinstance(source, DenseIndex)
            matrix = source.matrix[:0]
        matrix.flags.writeable = False
        return matrix


def dense_matrix(blocks):
    parts = np.stack([v for b in blocks for v in b.rows])
    starts = (
        None
        if len(parts) == len(blocks)
        else np.cumsum([0] + [len(b.rows) for b in blocks[:-1]])
    )
    return parts, starts


def _space_rows(docs, space):
    """Return eligible sequence indices, never absolute catalog rows."""
    segment = getattr(docs, "_segment", None)
    if segment is not None:
        index = segment.indexes.get(space)
        if index is None:
            return (), None
        if index.kind == "graph":
            return index.matching(docs._rows), index.kind
        if isinstance(index, CompositeSpaceIndex):
            # Catalog sequences already exclude tombstones and replaced rows.
            if (
                index.base is not None
                and index.base.doc_rows is None
                and (
                    (index.delta is not None and index.delta.doc_rows is None)
                    or segment.delta is None
                )
            ):
                return np.arange(len(docs), dtype=np.int32), index.kind
            return index.matching(docs._rows), index.kind
        if index.doc_rows is None:
            return np.arange(len(docs), dtype=np.int32), index.kind
        return np.flatnonzero(index.doc_to_pos[docs._rows] >= 0), index.kind
    indices = [i for i, d in enumerate(docs) if space in d["blocks"]]
    if not indices:
        return (), None
    blocks = docs[indices[0]]["blocks"]
    segment = getattr(blocks, "_segment", None)
    kind = (
        segment.indexes[space].kind
        if segment is not None and space in segment.indexes
        else blocks[space].kind
    )
    return np.asarray(indices, dtype=np.int32), kind


def _index_rows(docs, indices, space, indexes):
    """Map eligible slots to one or two physical indexes, preserving draw order."""
    segment = getattr(docs, "_segment", None)
    if segment is not None:
        rows = docs._rows
        slots = np.asarray(indices)
        # A full, strictly increasing selection can borrow even a masked or
        # reversed view's physical row codes directly.
        if not (
            len(slots) == len(rows)
            and len(slots)
            and slots[0] == 0
            and slots[-1] == len(rows) - 1
            and np.all(slots[1:] > slots[:-1])
        ):
            rows = rows[slots]
        index = segment.indexes[space]
    else:
        # Shadow scoring and scoped requests may pass a list of views.
        segment = getattr(docs[indices[0]]["blocks"], "_segment", None)
        index = indexes.get(space) if indexes else None
        if segment is None:
            if (
                index is None
                or isinstance(index, CompositeSpaceIndex)
                or index.ids is None
            ):
                return None
            if isinstance(index, DenseIndex) and index.ivf is not None:
                # Legacy IDs stay in document order even when the matrix
                # and inverse norms have been permuted together.
                mapping = index.doc_to_pos
                if index.doc_rows is not None:
                    mapping = mapping[index.doc_rows]
                by_id = dict(zip(index.ids, mapping, strict=True))
            else:
                by_id = {doc_id: pos for pos, doc_id in enumerate(index.ids)}
            positions = np.fromiter(
                (by_id.get(docs[i]["id"], -1) for i in indices),
                np.int32,
                count=len(indices),
            )
            if np.any(positions < 0):
                return None
            return ((index, slice(None), positions),)
        if not isinstance(index, CompositeSpaceIndex):
            index = segment.indexes[space]
        rows = np.empty(len(indices), np.int32)
        for pos, i in enumerate(indices):
            blocks = docs[i]["blocks"]
            owner = getattr(blocks, "_segment", None)
            if owner is None:
                return None
            source = owner.indexes[space]
            if isinstance(index, CompositeSpaceIndex):
                if source is not index.base and source is not index.delta:
                    return None
                rows[pos] = blocks._row if source is index.base else ~blocks._row
            elif source is index:
                rows[pos] = blocks._row
            else:
                return None
    if isinstance(index, CompositeSpaceIndex):
        groups = tuple(index.groups(rows))
        if sum(len(pos) for _, _, pos in groups) != len(rows):
            raise KeyError(space)
        return groups
    positions = rows if index.doc_to_pos is None else index.doc_to_pos[rows]
    if np.any(positions < 0):
        raise KeyError(space)
    return ((index, slice(None), positions),)


def _span_rows(starts, lengths, capacity):
    """Expand consecutive part ranges without an array of all offsets."""
    ends = np.cumsum(lengths)
    shifts = starts + lengths - ends
    for start in range(0, int(ends[-1]), capacity):
        rows = np.arange(start, min(start + capacity, ends[-1]))
        owners = np.searchsorted(ends, rows, side="right")
        rows += shifts[owners]
        yield rows, owners


def _dense_tiles(groups, matrices, capacity, *, centers=False):
    """Yield virtual part addresses and, for multipart tiles, their owners.

    Preserve global part order, including a document split across BLAS tiles.
    A one-row gap separates the two physical matrices in the virtual address
    space so a consecutive run can never straddle two allocations.
    """
    multipart = not centers and any(i.starts is not None for i, _, _ in groups)
    if len(groups) == 1 and not multipart:
        positions = groups[0][2]
        for start in range(0, len(positions), capacity):
            yield positions[start : start + capacity], None
        return

    n = sum(len(pos) for _, _, pos in groups)
    if multipart:
        rows = np.empty(capacity, np.int64)
        owners = np.empty(capacity, np.int64)
        used = 0
    for start in range(0, n, capacity):
        stop = min(n, start + capacity)
        first = np.empty(stop - start, np.int64)
        sizes = np.ones(stop - start, np.int32) if multipart else None
        offset = 0
        for (index, out, pos), matrix in zip(groups, matrices, strict=True):
            if len(groups) == 1:
                slots, positions = slice(None), pos[start:stop]
            else:
                bounds = np.asarray([start, stop], dtype=out.dtype)
                left, right = np.searchsorted(out, bounds)
                slots, positions = out[left:right] - start, pos[left:right]
            if sizes is not None and index.starts is not None:
                begins = index.starts[positions]
                sizes[slots] = index.ends[positions] - begins
            else:
                begins = positions
            first[slots] = begins + offset
            offset += len(matrix) + 1
        if sizes is None:
            yield first, None
            continue
        # Fill the end of the previous tile before starting the next one.
        for parts, docs in _span_rows(first, sizes, capacity):
            cursor = 0
            while cursor < len(parts):
                count = min(capacity - used, len(parts) - cursor)
                span = slice(cursor, cursor + count)
                rows[used : used + count] = parts[span]
                owners[used : used + count] = start + docs[span]
                cursor += count
                used += count
                if used == capacity:
                    yield rows, owners
                    used = 0
    if multipart and used:
        yield rows[:used], owners[:used]


def _gather_into(target, matrices, rows, cuts):
    """Copy or upcast consecutive runs directly, bounding scattered gathers."""
    boundary = len(matrices[0]) + 1
    if len(cuts) <= 16:
        start = 0
        for stop in (*cuts, len(rows)):
            src = int(rows[start])
            matrix = matrices[0]
            if src >= boundary:
                matrix, src = matrices[1], src - boundary
            target[start:stop] = matrix[src : src + stop - start]
            start = stop
        return
    # Advanced indexing copies the selected rows even when assigning to an
    # existing array. Limit each such allocation to about one MiB.
    stride = max(1, (1 << 20) // matrices[0].strides[0])
    for start in range(0, len(rows), stride):
        span = slice(start, start + stride)
        pos = rows[span]
        if len(matrices) == 1:
            target[span] = matrices[0][pos]
        else:
            base = pos < boundary
            target[span][base] = matrices[0][pos[base]]
            target[span][~base] = matrices[1][pos[~base] - boundary]


def _dense_scores(groups, queries, *, centers=False, out=None):
    # Identical tile shapes on either side of compaction preserve BLAS rounding.
    matrices = [i.centers if centers else i.matrix for i, _, _ in groups]
    norms = [i.center_inv_norms if centers else i.inv_norms for i, _, _ in groups]
    queries = queries.astype(np.float32, copy=False)
    n = sum(len(pos) for _, _, pos in groups)
    width, count = queries.shape
    capacity = _dense_capacity(width, count)
    result = np.empty((n, count), np.float32) if out is None else out
    flat_buf = getattr(_TLS, "dense_buf", None)
    partial = None
    written = 0
    for rows, owners in _dense_tiles(groups, matrices, TILE, centers=centers):
        if owners is None:
            scores = result[written : written + len(rows)]
        else:
            if partial is None:
                partial = np.empty((len(rows), count), np.float32)
            scores = partial[: len(rows)]
        tile_cuts = np.flatnonzero(np.diff(rows) != 1) + 1 if len(rows) > 1 else ()
        contiguous_tile = len(tile_cuts) == 0
        size = min(capacity, len(rows))
        for start in range(0, len(rows), size):
            if count == 1:
                # Overlap the last sub-tile of a wide matrix. A short final
                # matvec can otherwise switch to a different BLAS reduction.
                start = min(start, len(rows) - size)
                stop = start + size
            else:
                stop = min(start + size, len(rows))
            cur = stop - start
            span = slice(start, stop)
            selected = rows[span]
            cuts = (
                ()
                if contiguous_tile
                else (np.flatnonzero(np.diff(selected) != 1) + 1 if cur > 1 else ())
            )
            slab = None
            if not len(cuts) and norms[0] is None:
                src = int(selected[0])
                matrix = matrices[0]
                if src > len(matrix):
                    src -= len(matrix) + 1
                    matrix = matrices[1]
                slab = matrix[src : src + cur]
            if slab is None or slab.ctypes.data % 16:
                need = cur * width
                if flat_buf is None or len(flat_buf) < need:
                    flat_buf = _TLS.dense_buf = np.empty(
                        max(need, (3 << 20) // 4), np.float32
                    )
                slab = flat_buf[:need].reshape(cur, width)
                _gather_into(slab, matrices, selected, cuts)
            np.matmul(slab, queries, out=scores[span])
        if norms[0] is not None:
            if len(norms) == 1:
                if contiguous_tile and len(rows):
                    r0 = int(rows[0])
                    scale = norms[0][r0 : r0 + len(rows)]
                else:
                    scale = norms[0][rows]
            else:
                scale = np.empty(len(rows), np.float32)
                _gather_into(scale, norms, rows, tile_cuts)
            scores *= scale[:, None]
        if owners is None:
            written += len(rows)
        else:
            offsets = np.r_[0, np.flatnonzero(np.diff(owners)) + 1]
            first, last = int(owners[0]), int(owners[-1]) + 1
            if first < written:
                np.maximum(scores[0], result[first], out=scores[0])
            np.maximum.reduceat(scores, offsets, axis=0, out=result[first:last])
            written = last
    return result


def sparse_scores(index, positions, batch, *, result=None, out=slice(None)):
    if result is None:
        result = np.empty((len(positions), len(batch)))
    accum = np.empty(len(index.part_to_pos))
    terms = index.unique_terms
    chunk = 65536
    for col, (query, _) in enumerate(batch):
        accum.fill(0)
        ids = np.fromiter(query, np.int64, len(query))
        weights = np.fromiter(query.values(), np.float64, len(query))
        locations = np.searchsorted(terms, ids)
        hits = np.flatnonzero(locations < len(terms))
        hits = hits[terms[locations[hits]] == ids[hits]]
        # Keep query order for exact signed accumulation. Each posting list
        # contains a part at most once, and the float64 product cannot overflow
        # for finite float32 query and document weights.
        for loc, weight in zip(locations[hits], weights[hits], strict=True):
            first, last = index.post_indptr[loc : loc + 2]
            for start in range(first, last, chunk):
                span = slice(start, min(start + chunk, last))
                parts = index.post_part_id[span]
                values = index.post_values[span]
                np.add.at(accum, parts, np.multiply(values, weight, dtype=np.float64))
        # Every document has at least one part, so the reduced prefix can
        # safely reuse the accumulator without clobbering unread parts.
        if len(accum) != index.doc_count:
            for start in range(0, index.doc_count, chunk):
                stop = min(start + chunk, index.doc_count)
                offsets = index.part_indptr[start : stop + 1]
                values = accum[offsets[0] : offsets[-1]]
                accum[start:stop] = np.maximum.reduceat(
                    values, offsets[:-1] - offsets[0]
                )
        # Only eligible documents contribute to the merged score matrix.
        for start in range(0, len(positions), chunk):
            span = slice(start, start + chunk)
            slots = span if isinstance(out, slice) else out[span]
            result[slots, col] = accum[positions[span]]
    return result


def _sparse_block_scores(blocks, batch):
    def dot(row, query):
        return sum(weight * row.get(term, 0.0) for term, weight in query.items())

    return np.asarray(
        [[max(dot(row, q) for row in b.rows) for q, _ in batch] for b in blocks],
        dtype=np.float64,
    )


def _uniform_length(index, positions):
    if index.uniform_length:
        return index.uniform_length
    parts = index.part_indptr[positions]
    if np.any(index.part_indptr[positions + 1] != parts + 1):
        return 0
    lengths = index.row_indptr[parts + 1] - index.row_indptr[parts]
    return int(lengths[0]) if np.all(lengths == lengths[0]) else 0


def _token_scores(groups, n, batch):
    # Choose the kernel from the eligible shapes. A previous version of a
    # document may have made its physical index nonuniform.
    lengths = {_uniform_length(index, pos) for index, _, pos in groups}
    length = lengths.pop() if len(lengths) == 1 else 0
    width = groups[0][0].tokens.shape[1]
    if length and n * length * max(width, max(len(q) for q, _ in batch)) <= 1_000_000:
        rows = np.empty((n, length, width), dtype=np.float32)
        for index, out, positions in groups:
            start = index.row_indptr[index.part_indptr[positions]]
            tokens = start[:, None] + np.arange(length)
            rows[out] = index.tokens[tokens]
            if index.token_inv_norms is not None:
                rows[out] *= index.token_inv_norms[tokens, None]
        return np.column_stack(
            [
                (q @ rows.swapaxes(1, 2)).max(axis=2).sum(axis=1, dtype=np.float64)
                for q, _ in batch
            ]
        )
    result = np.full((n, len(batch)), -np.inf)
    for index, out, positions in groups:
        norms = index.token_inv_norms
        slots = range(n) if len(groups) == 1 else out
        for i, pos in zip(slots, positions, strict=True):
            for part in range(index.part_indptr[pos], index.part_indptr[pos + 1]):
                span = slice(index.row_indptr[part], index.row_indptr[part + 1])
                inverse = norms[span] if norms is not None else None
                for j, (q, _) in enumerate(batch):
                    value = vectors.maxsim(q, index.tokens[span], inverse)
                    result[i, j] = max(result[i, j], value)
    return result


def _merged_sparse_scores(groups, n, batch):
    if len(groups) == 1:
        index, _, positions = groups[0]
        return sparse_scores(index, positions, batch)
    result = np.empty((n, len(batch)))
    for index, out, positions in groups:
        sparse_scores(index, positions, batch, result=result, out=out)
    return result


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
        [[max(vectors.maxsim(q, m) for m in b.rows) for q, _ in batch] for b in blocks]
    )


def _cone_baseline_30(sims):
    """Exact capped linear quantile of the eligible, clamped dense scores."""
    n, width = sims.shape
    if n <= 512:
        return np.minimum(0.78, np.quantile(sims, 0.30, axis=0))

    rank = 0.30 * (n - 1)
    lo, hi = int(rank), int(np.ceil(rank))
    neighbors = np.empty((2, width), dtype=sims.dtype)
    scale = np.float32(2047 / 0.785)
    bins = np.empty(n, dtype=np.intp)
    for i, col in enumerate(sims.T):
        # Negative cosines have already been clipped to zero. This atom alone
        # often covers both ranks, so skip building the histogram in that case.
        if np.count_nonzero(col == 0) > hi:
            neighbors[:, i] = 0
            continue
        np.multiply(col, scale, out=bins, casting="unsafe")
        np.minimum(bins, 2047, out=bins)
        counts = np.bincount(bins, minlength=2048).cumsum()
        left, right = counts.searchsorted((lo, hi), side="right")
        if left == 2047:  # Both neighbors exceed the cap.
            neighbors[:, i] = 1
            continue
        mask = bins == left
        if right != left:
            mask |= bins == right
        sub = col[mask]
        offset = counts[left - 1] if left else 0
        lower, upper = lo - offset, hi - offset
        sub.partition((lower,) if lower == upper else (lower, upper))
        neighbors[:, i] = sub[lower], sub[upper]
        del sub, mask
    # Interpolate just the adjacent order statistics with NumPy's own rounding
    # and dtype promotion, including the float32 path on newer NumPy versions.
    return np.minimum(0.78, np.quantile(neighbors, rank - lo, axis=0))


def _pool_tiles(
    sims, kind, pool, *args, baseline=None, score_range=None, align=TILE
):
    """Apply independent row reductions once the global cone is known."""
    n, cols = sims.shape
    if kind == "dense" and n >= 8:
        base = _cone_baseline_30(sims) if baseline is None else baseline
        denom = np.maximum(1e-6, 1.0 - base)
        if base.dtype == sims.dtype and not base.any():
            base = None
    else:
        base = None

    # Limit each worker's largest double-precision array to one MiB.
    step = min(TILE, max(1, (1 << 20) // (8 * max(1, cols))))

    adj_dtype = (
        np.result_type(sims.dtype, base.dtype, denom.dtype)
        if base is not None
        else sims.dtype
    )

    def reduce_range(first, last):
        if score_range is not None:
            score_range(first, last)
        adj_buf = None
        if base is not None and last > first:
            need = min(step, last - first) * cols
            key = "adj_f32" if adj_dtype == np.float32 else "adj_f64"
            adj_buf = getattr(_TLS, key, None)
            if adj_buf is None or len(adj_buf) < need:
                adj_buf = np.empty(max(need, 1 << 17), adj_dtype)
                setattr(_TLS, key, adj_buf)
        for start in range(first, last, step):
            stop = min(last, start + step)
            span = slice(start, stop)
            unit = sims[span]
            if base is None:
                pool(span, unit, unit, *args)
            else:
                assert adj_buf is not None
                m = stop - start
                adjusted = adj_buf[: m * cols].reshape(m, cols)
                np.subtract(unit, base, out=adjusted)
                np.maximum(adjusted, 0, out=adjusted)
                adjusted /= denom
                pool(span, unit, adjusted, *args)

    if sims.size < 262_144 and score_range is None:
        reduce_range(0, n)
        return
    # NumPy releases the GIL during exp and sum. Keep complete rows on one
    # worker, with disjoint output slices and a bounded number of live tiles.
    workers = 2 if n < 65_536 else (6 if cols <= 16 else 4)
    _run_parallel(n, align, workers, reduce_range)


def _probe_lists(ivf, refs, depth):
    """Union nearest lists per reference, plus a fixed discovery reserve."""
    k = len(ivf.centroids)
    selected = np.zeros(k, dtype=bool)
    selected[np.linspace(0, k - 1, min(k, max(8, k // 32)), dtype=np.int32)] = True
    empty = np.diff(ivf.list_indptr) == 0
    positive = [v for v, w in refs if w > 0]
    negative = [v for v, w in refs if w < 0]
    for references, count in (
        (positive, depth),
        (negative, min(k, max(12, depth // 2))),
    ):
        if not references:
            continue
        # Tile even very long dislike histories. Preserve the maximum across
        # tiles for the negatives-only search for a distant neighborhood.
        farthest = np.full(k, -np.inf, np.float32) if not positive else None
        for start in range(0, len(references), 32):
            queries = np.stack(references[start : start + 32])
            affinity = queries @ ivf.centroids.T
            # Empty lists can tie a populated list on duplicate vectors.
            affinity[:, empty] = -np.inf
            best = np.argpartition(-affinity, count - 1, axis=1)[:, :count]
            selected[best] = True
            if farthest is not None:
                np.maximum(farthest, affinity.max(axis=0), out=farthest)
        if farthest is not None:
            farthest[empty] = np.inf
            selected[np.argpartition(farthest, depth - 1)[:depth]] = True
    return selected


def _expand_ivf_lists(list_indptr: np.ndarray, lists: np.ndarray) -> np.ndarray:
    """Materialize physical IVF positions for selected clusters via merged spans."""
    chosen = np.flatnonzero(lists)
    if not len(chosen):
        return np.empty(0, dtype=np.int32)
    starts = list_indptr[chosen]
    stops = list_indptr[chosen + 1]
    keep = stops > starts
    if not keep.all():
        starts, stops = starts[keep], stops[keep]
        if not len(starts):
            return np.empty(0, dtype=np.int32)
    if len(starts) > 1:
        gap = starts[1:] != stops[:-1]
        starts = np.r_[starts[0], starts[1:][gap]]
        stops = np.r_[stops[:-1][gap], stops[-1]]
    total = int((stops - starts).sum())
    positions = np.empty(total, dtype=np.int32)
    cursor = 0
    for s, e in zip(starts.tolist(), stops.tolist(), strict=True):
        cnt = e - s
        positions[cursor : cursor + cnt] = np.arange(s, e, dtype=np.int32)
        cursor += cnt
    return positions


def _missing_ascending_rows(rows: np.ndarray, width: int) -> np.ndarray | None:
    """Locate a small number of missing [0, width) integers in O(gaps * log N)."""
    n = len(rows)
    gaps = width - n
    if gaps <= 0 or gaps > 32 or not n or rows.strides[0] <= 0:
        return None
    if int(rows[0]) < 0 or int(rows[-1]) >= width:
        return None
    missing = []
    stack = [(0, n, 0, width)]
    while stack:
        lo_i, hi_i, lo_v, hi_v = stack.pop()
        if (hi_v - lo_v) - (hi_i - lo_i) <= 0:
            continue
        if lo_i == hi_i:
            missing.extend(range(lo_v, hi_v))
            continue
        mid = (lo_i + hi_i) >> 1
        val = int(rows[mid])
        if val < lo_v or val >= hi_v:
            return None
        if (hi_v - (val + 1)) - (hi_i - (mid + 1)) > 0:
            stack.append((mid + 1, hi_i, val + 1, hi_v))
        if (val - lo_v) - (mid - lo_i) > 0:
            stack.append((lo_i, mid, lo_v, val))
    if len(missing) != gaps:
        return None
    return np.asarray(missing, dtype=np.int32)


def _ivf_signal(docs, indices, space, refs, budget, *, extra_slots=None):
    """Score selected base slabs and every eligible delta row, in physical order."""
    segment = getattr(docs, "_segment", None)
    if segment is None:
        return None
    index = segment.indexes[space]
    composite = isinstance(index, CompositeSpaceIndex)
    base = index.base if composite else index
    if not isinstance(base, DenseIndex) or base.ivf is None:
        return None
    ivf = base.ivf
    m = len(ivf.pos_to_doc_row)
    n = len(indices)
    # Small, explicitly enabled indexes would otherwise never be searchable.
    floor = min(16_384, m // 8)
    target = min(n, max(min(4096, m // 4), budget * 32))
    if n <= max(floor, ivf.ivf_min_docs // 8, target) or not any(w for _, w in refs):
        return None

    rows = docs._rows if n == len(docs) else docs._rows[indices]
    # Row codes are signed in a composite catalog. Negative codes address
    # slots at the end of this inverse, disjoint from the base's row range.
    assert base.doc_to_pos is not None
    width = len(base.doc_to_pos)
    inverse = None
    missing = None
    if composite or not docs.is_public_full or len(docs) != width:
        if not composite and n == len(docs):
            missing = _missing_ascending_rows(rows, width)
        if missing is None:
            extra = segment.delta.n if composite and segment.delta is not None else 0
            inverse = np.full(width + extra, -1, dtype=np.int32)
            inverse[rows] = indices

    delta_slots = np.flatnonzero(rows < 0) if composite else ()
    k = len(ivf.centroids)
    depth = min(k, max(24, (8 * k + 99) // 100))
    sizes = np.diff(ivf.list_indptr)
    while True:
        if depth == k:
            return None
        lists = _probe_lists(ivf, refs, depth)
        raw_count = int(sizes[lists].sum())
        if raw_count + len(delta_slots) < target:
            depth = min(k, 2 * depth)
            continue
        positions = _expand_ivf_lists(ivf.list_indptr, lists)
        doc_rows = ivf.pos_to_doc_row[positions]
        if missing is not None:
            if len(missing) == 1:
                m0 = missing[0]
                valid = doc_rows != m0
                if not valid.all():
                    positions, doc_rows = positions[valid], doc_rows[valid]
                slots = (doc_rows - (doc_rows > m0)).astype(np.int32, copy=False)
            else:
                idx = np.searchsorted(missing, doc_rows)
                hit = (idx < len(missing)) & (
                    missing[np.minimum(idx, len(missing) - 1)] == doc_rows
                )
                if hit.any():
                    keep = ~hit
                    positions, doc_rows, idx = (
                        positions[keep],
                        doc_rows[keep],
                        idx[keep],
                    )
                slots = (doc_rows - idx).astype(np.int32, copy=False)
        elif inverse is not None:
            slots = inverse[doc_rows]
            valid = slots >= 0
            positions, slots = positions[valid], slots[valid]
        else:
            slots = doc_rows
        if len(slots) + len(delta_slots) >= target:
            break
        depth = min(k, 2 * depth)
    if len(slots) + len(delta_slots) == n or not len(slots):
        return None

    # The calibration sample spans document order, independent of the
    # chosen lists. Replace a very selective sketch with eligible quantiles.
    sketch_pos = ivf.sketch_pos
    if missing is not None:
        s_docs = ivf.pos_to_doc_row[sketch_pos]
        sketch_pos = (
            sketch_pos[s_docs != missing[0]]
            if len(missing) == 1
            else sketch_pos[~np.isin(s_docs, missing)]
        )
    elif inverse is not None:
        sketch_pos = sketch_pos[inverse[ivf.pos_to_doc_row[sketch_pos]] >= 0]
    if len(sketch_pos) < 128 or len(delta_slots):
        sample = indices[np.linspace(0, n - 1, min(n, 4096), dtype=np.int32)]
        sketch = _index_rows(docs, sample, space, segment.indexes)
    else:
        sketch = ((base, slice(None), np.sort(sketch_pos)),)

    doc_len = len(docs)
    obuf = getattr(_TLS, "offsets_buf", None)
    if obuf is None or len(obuf) < doc_len:
        obuf = _TLS.offsets_buf = np.empty(doc_len, dtype=np.int32)
    offsets = obuf[:doc_len]
    if extra_slots is not None and len(extra_slots):
        # Score graph hits outside the probed lists in the same calibrated
        # pass. All dense delta rows are already included below.
        extra_rows = docs._rows[extra_slots]
        in_base = extra_rows >= 0
        extra_slots = extra_slots[in_base]
        extra_pos = base.doc_to_pos[extra_rows[in_base]]
        offsets[extra_slots] = -1
        offsets[slots] = 0
        add = (extra_pos >= 0) & (offsets[extra_slots] < 0)
        if add.any():
            positions = np.concatenate((positions, extra_pos[add]))
            slots = np.concatenate((slots, extra_slots[add]))

    if len(delta_slots):
        delta = index.delta
        local = ~rows[delta_slots]
        if delta.doc_to_pos is not None:
            local = delta.doc_to_pos[local]
        split = len(slots)
        slots = np.concatenate((slots, indices[delta_slots]))
        groups = (
            (base, np.arange(split, dtype=np.int32), positions),
            (delta, np.arange(split, len(slots), dtype=np.int32), local),
        )
    else:
        groups = ((base, slice(None), positions),)
    signal = _score_groups(docs, slots, space, refs, groups, sketch)
    # fuse and evidence require sorted request indices. Keep the much
    # larger vector reads contiguous and reorder only the scalar outputs.
    offsets.fill(-1)
    offsets[slots] = np.arange(len(slots), dtype=np.int32)
    present = offsets >= 0
    ordered = np.flatnonzero(present).astype(np.int32)
    order = offsets[ordered]
    if n == doc_len:
        skipped = ~present
    else:
        skipped = np.zeros(doc_len, dtype=bool)
        skipped[indices] = ~present[indices]
    has_neg = any(w < 0 for _, w in refs)
    raw_ord = signal.raw[order]
    if has_neg:
        neg_ord = signal.negative[order]
    else:
        zbuf = getattr(_TLS, "zeros_f64", None)
        if zbuf is None or len(zbuf) < len(order):
            zbuf = np.zeros(max(len(order), TILE), dtype=np.float64)
            zbuf.flags.writeable = False
            _TLS.zeros_f64 = zbuf
        neg_ord = zbuf[: len(order)]
    return Signal(
        "dense",
        ordered,
        raw_ord,
        np.clip(raw_ord, 0.0, 1.0),
        signal.positive[order],
        neg_ord,
        skipped,
        signal.probe_units,
        _zero_neg=not has_neg,
    )


def _graph_matches_all(docs, index):
    if not hasattr(docs, "_rows"):
        return False
    if isinstance(index, CompositeGraphIndex):
        return (
            not index.changed_members
            and index.base.doc_to_pos is None
            and (not index.delta_ids or bool(index.members.all()))
        )
    return index.doc_to_pos is None


def graph_signal(docs, space, refs, index):
    """Score an eligible graph, eliding the full row range for broad queries."""
    if len(docs) > 1024 and _graph_matches_all(docs, index):
        return score_graph(docs, None, refs, index, sparse=True)
    indices, _ = _space_rows(docs, space)
    if not len(indices):
        return None
    return score_graph(docs, indices, refs, index, sparse=len(indices) > 1024)


def score_graph(docs, indices, refs, index, *, sparse=False):
    """Calibrate only the reached mass, preserving membership for measured zeros."""
    shadow = not hasattr(docs, "_rows")
    if indices is None and (shadow or not sparse):
        indices = np.arange(len(docs), dtype=np.int32)
    full = indices is None or len(indices) == len(docs)
    if shadow or not sparse or not full:
        indices = np.asarray(indices, dtype=np.int32)

    def channel(positive):
        codes, mass, bridges = graph_walk.walk(index, refs, positive=positive)
        if not len(codes):
            return codes, mass, None, mass
        if shadow:
            # A sampled list of cards must not determine the saturation scale.
            vertices = np.fromiter(
                (index.vertex(docs[i]["id"]) for i in indices), np.int32
            )
            keep = np.isin(vertices, codes)
            positions = indices[keep]
            source = np.searchsorted(codes, vertices[keep])
        else:
            positions = docs._find_rows(index.documents(codes))
            if not full:
                hits = np.searchsorted(indices, positions)
                valid = np.flatnonzero(hits < len(indices))
                positions = positions[valid]
                positions = positions[indices[hits[valid]] == positions]
            source = np.searchsorted(codes, docs._rows[positions])
        values = mass[source]
        via = None if bridges is None else bridges[source]
        return positions, values, via, mass if shadow else values

    pos_hits, pos_values, bridges, pos_mass = channel(True)
    neg_hits, neg_values, _, neg_mass = channel(False)
    members = None
    if sparse:
        members = len(docs) if full else indices
        indices = np.union1d(pos_hits, neg_hits).astype(np.int32, copy=False)
    raw = np.zeros(len(indices))
    neg = np.zeros(len(indices))
    hits = np.searchsorted(indices, pos_hits)
    raw[hits] = pos_values
    neg[np.searchsorted(indices, neg_hits)] = neg_values
    via = None
    if bridges is not None:
        valid = np.flatnonzero(bridges != graph_walk.NO_VIA)
        order = valid[np.argsort(hits[valid])]
        via = _Bridges(index, hits[order], bridges[order])
    anchor = pos_mass if len(pos_mass) else neg_mass
    scale = max(1e-6, float(np.quantile(anchor, 0.75))) if len(anchor) else 1e-6
    pos = raw / (scale + raw)
    neg /= scale + neg
    strongest = np.maximum(pos, neg)
    penalty = np.where(neg >= pos, neg, neg * np.maximum(0.0, neg - 0.5 * pos))
    pos[neg > pos] *= 1.0 - neg[neg > pos]
    return Signal(
        "graph", indices, raw, strongest, pos, -penalty, via=via, members=members
    )


def score(docs, indices, space, refs, indexes):
    available = indexes or getattr(getattr(docs, "_segment", None), "indexes", {})
    if space in available and available[space].kind == "graph":
        return score_graph(docs, indices, refs, available[space])
    groups = _index_rows(docs, indices, space, indexes)
    return _score_groups(docs, indices, space, refs, groups)


def _score_groups(docs, indices, space, refs, groups, sketch=None):
    n = len(indices)
    raw = np.full(n, -np.inf)
    strongest = np.zeros(n)
    if groups:
        kind = groups[0][0].kind
    else:
        blocks = [docs[i]["blocks"][space] for i in indices]
        kind = blocks[0].kind
        if kind == "dense":
            parts, starts = dense_matrix(blocks)

    def dense_units(sims, span):
        np.maximum(raw[span], sims.max(axis=1), out=raw[span])
        np.clip(raw[span], 0.0, 1.0, out=strongest[span])
        return np.clip(sims, 0.0, 1.0, out=sims)

    def similarities(batch):
        if kind == "dense":
            queries = np.stack([v for v, _ in batch]).T
            if groups:
                sims = _dense_scores(groups, queries)
            else:
                sims = parts @ queries
                if starts is not None:
                    sims = np.maximum.reduceat(sims, starts, axis=0)
        elif kind == "sparse":
            sims = (
                _merged_sparse_scores(groups, n, batch)
                if groups
                else _sparse_block_scores(blocks, batch)
            )
        elif groups:
            sims = _token_scores(groups, n, batch)
        else:
            sims = _matrix_scores(blocks, batch)
        # Keep raw evidence before saturation. The negative gate, in contrast,
        # compares unit similarities before the dense cone adjustment.
        if kind == "dense":
            return dense_units(sims, slice(None))
        np.maximum(raw, sims.max(axis=1), out=raw)
        np.maximum(sims, 0.0, out=sims)
        if kind == "sparse":
            for i in range(0, n, TILE):
                part = sims[i : i + TILE]
                part /= 1 + part
        elif kind == "multivector":
            sims /= np.array([len(v) for v, _ in batch])
        np.minimum(sims, 1.0, out=sims)
        np.maximum(strongest, sims.max(axis=1), out=strongest)
        return sims

    probe_units = None

    def pool_batch(batch, pool, *args):
        nonlocal probe_units
        baseline = None
        queries = None
        if sketch is not None:
            queries = np.stack([v for v, _ in batch]).T
            sample = _dense_scores(sketch, queries)
            baseline = _cone_baseline_30(np.clip(sample, 0.0, 1.0, out=sample))
        score_range = None
        align = TILE
        if (
            kind == "dense"
            and groups
            and len(groups) == 1
            and groups[0][0].starts is None
            and n >= 4 * TILE
            and len(batch) > 1
        ):
            if queries is None:
                queries = np.stack([v for v, _ in batch]).T
            index, _, positions = groups[0]
            cols = len(batch)
            align = _dense_capacity(queries.shape[0], cols)
            f_order = sketch is not None and cols < 8
            need = n * cols
            if not f_order and need * 4 <= 16 << 20:
                bkey = (
                    "sims_pos_buf"
                    if pool is pool_positive and not multiple
                    else "sims_buf"
                )
                sbuf = getattr(_TLS, bkey, None)
                if sbuf is None or len(sbuf) < need:
                    sbuf = np.empty(need, np.float32)
                    setattr(_TLS, bkey, sbuf)
                sims = sbuf[:need].reshape(n, cols)
            else:
                sims = np.empty(
                    (n, cols), np.float32, order="F" if f_order else "C"
                )

            def fill_range(first, last):
                span = slice(first, last)
                tile = ((index, slice(None), positions[span]),)
                _dense_scores(tile, queries, out=sims[span])
                dense_units(sims[span], span)

            if sketch is None:
                workers = 2 if n < 65_536 else (6 if cols <= 16 else 4)
                _run_parallel(n, align, workers, fill_range)
            else:
                score_range = fill_range
        else:
            sims = similarities(batch)
        # Reuse this batch to screen interest matches during shortlisting.
        # Never retain an unbounded score matrix or additional vector rows.
        if (
            sketch is not None
            and pool is pool_positive
            and not multiple
            and len(batch) > 1
            and sims.nbytes <= 16 << 20
        ):
            probe_units = indices, sims
        _pool_tiles(
            sims,
            kind,
            pool,
            *args,
            baseline=baseline,
            score_range=score_range,
            align=align,
        )

    pos_refs = [r for r in refs if r[1] > 0]
    neg_refs = [r for r in refs if r[1] < 0]
    positive = np.zeros(n)
    penalty = np.zeros(n)
    multiple = len(pos_refs) > 32
    if multiple or neg_refs:
        pmax = np.full(n, -np.inf)
    if multiple:
        gate_sum = np.zeros(n)
        gate_val = np.zeros(n)

    def pool_positive(span, unit, adj, pw, unit_weights, final):
        if len(pos_refs) == 1 and unit_weights:
            # A single unit-weight reference has gate and mass equal to 1.
            peak = adj[:, 0].astype(np.float64, copy=False)
            if neg_refs:
                pmax[span] = peak
            positive[span] = 0.6 * peak + 0.4 * peak
            return
        peak = (
            strongest[span]
            if unit is adj and not multiple
            else adj.max(axis=1).astype(np.float64, copy=False)
        )
        # Only a tile of the log-sum-exp and weighted scores is float64.
        need = adj.size
        gbuf = getattr(_TLS, "gates_buf", None)
        if gbuf is None or len(gbuf) < need:
            gbuf = _TLS.gates_buf = np.empty(max(need, 1 << 17), np.float64)
        gates = gbuf[:need].reshape(adj.shape)
        if unit_weights:
            best = peak
        else:
            np.multiply(adj, pw, out=gates)
            best = gates.max(axis=1)
        if multiple:
            peak = np.maximum(peak, pmax[span])
            rescale = np.exp((pmax[span] - peak) / 0.06)
        if multiple or neg_refs:
            pmax[span] = peak
        np.subtract(adj, peak[:, None], out=gates)
        gates /= 0.06
        np.exp(gates, out=gates)
        if not unit_weights:
            gates *= pw
        mass = gates.sum(axis=1)
        gates *= adj
        value = gates.sum(axis=1)
        if multiple:
            best = np.maximum(best, positive[span])
            mass += gate_sum[span] * rescale
            value += gate_val[span] * rescale
            if not final:
                positive[span], gate_sum[span], gate_val[span] = best, mass, value
                return
        positive[span] = 0.6 * best + 0.4 * value / np.maximum(1.0, mass)

    for start in range(0, len(pos_refs), 32):
        batch = pos_refs[start : start + 32]
        pw = np.asarray([w for _, w in batch])
        unit_weights = np.all(pw == 1)
        pool_batch(
            batch,
            pool_positive,
            pw,
            unit_weights,
            start + 32 >= len(pos_refs),
        )

    if pos_refs and neg_refs:
        pos_raw_max = strongest.copy()
        neg_adj_max = np.zeros(n)

    def pool_negative(span, unit, adj, nw):
        if pos_refs:
            np.maximum(neg_adj_max[span], adj.max(axis=1), out=neg_adj_max[span])
            # Attenuate collateral overlap when an item matches a positive
            # hobby much more strongly.
            excess = np.maximum(0.0, adj - 0.5 * np.maximum(0.0, pmax[span, None]))
            adj = np.where(unit >= pos_raw_max[span, None], adj, adj * excess)
        np.minimum(penalty[span], (adj * nw).min(axis=1), out=penalty[span])

    for start in range(0, len(neg_refs), 32):
        batch = neg_refs[start : start + 32]
        nw = np.asarray([w for _, w in batch])
        pool_batch(batch, pool_negative, nw)
    if pos_refs and neg_refs:
        np.multiply(positive, 1.0 - neg_adj_max, out=positive, where=neg_adj_max > pmax)

    return Signal(
        kind,
        np.asarray(indices),
        raw,
        strongest,
        positive,
        penalty,
        probe_units=probe_units,
    )


def _top_k_stable(order, values, k):
    """Highest k by score, settling threshold ties in the supplied order."""
    if k <= 0:
        return order[:0]
    if len(order) <= k:
        return order[np.argsort(-values, kind="stable")]
    split = len(order) - k
    if np.all(values == values[0]):
        return order[:k]
    threshold = np.partition(values, split)[split]
    above = np.flatnonzero(values > threshold)
    need = k - len(above)
    tied = np.flatnonzero(values == threshold)[:need]
    if not len(above):
        return order[tied]
    return order[
        np.concatenate((above[np.argsort(-values[above], kind="stable")], tied))
    ]


def fuse(n, signals, weights, *, need_matched=True, out=None):
    if len(signals) == 1:
        name, signal = next(iter(signals.items()))
        # rank_scores supplies a sorted subset of eligible positions.
        if not weights or weights[name] == 1:
            if signal._zero_neg:
                total = np.clip(signal.positive, -1.0, 1.0)
            else:
                total = signal.score
                np.clip(total, -1.0, 1.0, out=total)
            if len(signal.indices) == n:
                return total, (np.ones(n, dtype=bool) if need_matched else None)
            if out is not None and len(out) >= n:
                scores = out[:n]
                scores.fill(0.0)
            else:
                scores = np.zeros(n)
            scores[signal.indices] = total
            matched = None
            if need_matched:
                matched = np.zeros(n, dtype=bool)
                matched[signal.member_rows] = True
            return scores, matched
    if out is not None and len(out) >= n:
        sums = out[:n]
        sums.fill(0.0)
    else:
        sums = np.zeros(n)
    if len(signals) == 2 and not need_matched:
        (a, left), (b, right) = signals.items()
        if left.skipped is not None:
            a, left, b, right = b, right, a, left
        if isinstance(left.members, int) and right.skipped is not None:
            # Full graph coverage plus one IVF probe needs only two possible
            # denominators. Avoid allocating and scanning a second N-vector.
            graph_weight = weights[a] if weights else 1.0
            dense_weight = weights[b] if weights else 1.0
            sums[left.indices] = np.clip(left.score, -1.0, 1.0) * graph_weight
            rows = right.indices
            joint = sums[rows] + np.clip(right.score, -1.0, 1.0) * dense_weight
            if graph_weight != 1:
                sums[left.indices] /= graph_weight
            sums[rows] = joint / (graph_weight + dense_weight)
            return sums, None
    mass = np.zeros(n)
    for space, signal in signals.items():
        w = weights[space] if weights else 1.0
        sums[signal.indices] += np.clip(signal.score, -1.0, 1.0) * w
        mass[signal.member_rows] += w
    return np.divide(sums, mass, out=sums, where=mass > 0), (
        mass > 0 if need_matched else None
    )


def _apply_adjust(scores, adjust):
    if scores is None:
        return adjust
    nz = np.flatnonzero(adjust)
    if len(nz):
        scores[nz] += adjust[nz]
    return scores


def _channel_top(order, channel, n, limit):
    """Rank measured zeros above negatives but below positive graph hits."""
    if isinstance(channel.members, int):
        local = np.zeros(n)
    else:
        local = np.full(n, -np.inf)
        if channel.members is not None:
            local[channel.members] = 0.0
    local[channel.indices] = channel.score
    best = _top_k_stable(order, local[order], min(limit, channel.member_count))
    # An IVF-filtered order can contain fewer members than the original pool.
    return best[local[best] != -np.inf]


def rank_scores(
    docs, refs, indexes, options, budget, order, adjust, shortlist, *, reuse=None
):
    """Return scores, reranked indices and compact evidence for the selected pool."""
    signals = {}
    cheap = {}
    late = {}
    n = len(docs)
    weights = options.space_weights
    available = indexes or getattr(getattr(docs, "_segment", None), "indexes", {})
    for space, queries in sorted(refs.items()):
        if not queries or weights and space not in weights:
            continue
        index = available.get(space)
        if index is not None and index.kind == "graph":
            signal = reuse.get(space) if reuse else None
            if signal is None:
                signal = graph_signal(docs, space, queries, index)
            if signal is not None:
                signals[space] = signal
            continue
        indices, kind = _space_rows(docs, space)
        if not len(indices):
            continue
        if kind == "multivector":
            late[space] = indices
        else:
            cheap[space] = indices, kind

    # Graph values are zero off the reached set. Backfill that set (including
    # adaptive-only graph proposals) before fusing, so likes and dislikes
    # retain their dense weight even outside the probed lists.
    probe = (
        options.retrieval_mode == "cascade"
        and len(cheap) == 1
        and next(iter(cheap.values()))[1] == "dense"
    )
    extra_slots = None
    if probe:
        hits = [
            s.indices
            for s in {**(reuse or {}), **signals}.values()
            if s.kind == "graph" and len(s.indices)
        ]
        if len(hits) == 1:
            extra_slots = hits[0]
        elif hits:
            extra_slots = np.unique(np.concatenate(hits))
    skipped = None
    for space, (indices, _) in cheap.items():
        prior = reuse.get(space) if reuse else None
        if (
            prior is not None
            and prior.skipped is not None
            and (
                not probe
                or late
                or (extra_slots is not None and prior.skipped[extra_slots].any())
            )
        ):
            prior = None
        if prior is None and probe:
            prior = _ivf_signal(
                docs, indices, space, refs[space], budget, extra_slots=extra_slots
            )
        signals[space] = prior or score(docs, indices, space, refs[space], indexes)
        skipped = signals[space].skipped

    # Keep the established order of accumulation and attribution tie breaks.
    signals = dict(sorted(signals.items()))
    if isinstance(order, Future):
        order = order.result()
    cascade = late and signals and options.retrieval_mode == "cascade" and n > budget
    if skipped is not None:
        # Never let a neutral default from an unprobed list win over a
        # measured negative score. Keep rows genuinely missing this space.
        order = order[~skipped[order]]
    candidates = order
    if cascade:
        initial, matched = fuse(n, signals, weights)
        assert matched is not None
        keep = np.zeros(n, dtype=bool)
        nz = np.flatnonzero(adjust)
        if len(nz):
            prelim = initial.copy()
            prelim[nz] += adjust[nz]
        else:
            prelim = initial
        keep[_top_k_stable(order, prelim[order], budget)] = True
        keep[shortlist(order, prelim)] = True
        for channel in signals.values():
            keep[_channel_top(order, channel, n, budget)] = True
        for indices in late.values():
            # An item with no cheaper comparable signal needs direct MaxSim.
            direct = ~matched[indices]
            if skipped is not None:
                direct &= ~skipped[indices]
            keep[indices] |= direct
        candidates = order[keep[order]]
    for space, indices in late.items():
        if cascade:
            indices = indices[keep[indices]]
        if len(indices):
            signals[space] = score(docs, indices, space, refs[space], indexes)
    scores = _apply_adjust(
        fuse(n, signals, weights, need_matched=False)[0] if signals else None,
        adjust,
    )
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
                if s.via is not None and s.positive[p] > 0:
                    via = s.via[p]
                    if via is not None:
                        result[i][space]["via_document_id"] = via
            elif s.members is not None:
                if not isinstance(s.members, int):
                    m = np.searchsorted(s.members, i)
                    if m == len(s.members) or s.members[m] != i:
                        continue
                result[i][space] = {
                    "kind": s.kind,
                    "raw": 0.0,
                    "similarity": 0.0,
                    "positive": 0.0,
                    "negative": 0.0,
                }
    return result


def _matrix_proposals(docs, refs, budget, order, indexes):
    """Use pooled rows to propose late-interaction matches beyond the cheap lists."""
    for space, queries in refs.items():
        indices, kind = _space_rows(docs, space)
        if not len(indices) or kind != "multivector":
            continue
        groups = _index_rows(docs, indices, space, indexes)
        if not groups:
            rows = np.stack([docs[i]["center"][space] for i in indices])
        affinity = np.zeros(len(indices))
        for query, weight in queries:
            if weight > 0:
                pooled = vectors.center(vectors.Block("multivector", [query]))
                scores = (
                    _dense_scores(groups, pooled[:, None], centers=True)[:, 0]
                    if groups
                    else rows @ pooled
                )
                np.maximum(affinity, weight * scores, out=affinity)
        local = np.full(len(docs), -np.inf)
        local[indices] = affinity
        yield from _top_k_stable(order, local[order], min(len(indices), budget))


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
            base.update(_matrix_proposals(docs, refs, depth, order, indexes))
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
    # A graph channel can propose a measured zero as a fallback. Keep those
    # proposals inside the same dense comparison set used by the primary pass.
    for channel in signals.values():
        if channel.skipped is not None:
            order = order[~channel.skipped[order]]
    keep = np.zeros(len(docs), dtype=bool)
    keep[dense_ids] = True
    for name, channel in signals.items():
        if name not in refs:
            continue
        keep[_channel_top(order, channel, len(docs), depth)] = True
    return order[keep[order]]
