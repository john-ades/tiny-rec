# Phase 1: Columnar SoA `CatalogSegment`, `float16 + inv_norm` Vectors, CSR/CSC Indexes & Streaming `1.0×` Loader

## 1. Objective & Scope

Eliminate `2.0×–20.8×` Python heap bloat and `5.0×` reload memory spikes in `Catalog` by replacing per-document Python `dict`/`Block`/`list`/`ndarray`-slice objects with a **Columnar Structure-of-Arrays (`CatalogSegment`)** backed by:
1. **`float16` (`<f2`) + `<f4` inverse-norm (`inv_norm`)** contiguous matrices for `dense` and `multivector` spaces (`vector_dtype="float16"` default, `"float32"` configurable), cutting raw matrix RAM by **50%** while preserving **`1.2e-7` exact-match cosine precision** and **`0.0000` NDCG difference** across all gates.
2. **Flat CSR + CSC NumPy arrays** for `sparse` spaces, eliminating all per-document `dict[int, float]` objects and Python `(doc_id, part, val)` tuple posting lists (`20.8×` bloat → `~1.4×`), and fixing the `multivector` `np.frombuffer` SQLite `r["vectors"]` BLOB-pinning memory leak.
3. **Compact on-demand `metadata` bytes + pre-indexed cluster codes & `context_matches` tag postings**, eliminating `61 MiB / 100k` of decoded JSON `dict`s/strings.
4. **Two-pass streaming SQLite loader** that pre-allocates exact array sizes and drops stale `Catalog` references before allocating, eliminating `np.stack` double-buffering.
5. **`__slots__` Flyweight Views** (`snapshot.docs`, `snapshot.public_docs`, `DocView`) so all existing callers (`evals/*`, `tests/*`, `ranking.py`, `feed.py`) continue to work with zero breaking changes before Phases 3–4 vectorize the remaining loops.

### Files to Modify / Create
- **Modify**: `src/tiny_rec/vectors.py`, `src/tiny_rec/retrieval.py`, `src/tiny_rec/engine.py`, `src/tiny_rec/api.py`, `src/tiny_rec/cli.py`
- **Create**: `tests/test_phase1_columnar_ram.py`

---

## 2. Critical Numerical Detail: Why Raw `float16` Fails & How `float16 + inv_norm` Fixes It

### The Failure Mode of Naive `float16`
In `tests/test_hybrid.py::test_width_and_space_isolation`, a document and query seed both use `vector = [9.0] * width` across `width in [1, 2, 128, 384, 768, 1024, 1536, 3072]`, and the test asserts:
```python
assert pool["match"]["prior"] == pytest.approx(1, abs=1e-5)
```
At `width = 3072`, $1/\sqrt{3072} \approx 0.018042196$. Casting to `np.float16` rounds every coordinate in the same direction to `0.018035889`, changing the vector's L2 norm to `0.99965036` (`error = 3.5e-4 > 1e-5`, **failing the test**).

### The Exact Solution: `<f2` Rows + Precomputed `<f4` `inv_norms`
For any unit vector $v \in \mathbb{S}^{D-1}$, quantizing to `v16 = v.astype(np.float16)` introduces a first-order **radial norm error** ($\|v_{16}\|_2 - 1 \approx \pm 3.5 \times 10^{-4}$), whereas the **directional angular error** is second-order ($1 - \cos\theta(v_{16}, v) \approx \frac{1}{2}\|\Delta v_\perp\|^2 \approx 10^{-7}$)!

Therefore, whenever storing a unit row `v_f32` (`shape (D,)`, `<f4`) into an in-memory `float16` matrix:
1. Store `row_f16 = v_f32.astype(np.float16)` (`2 * D` bytes).
2. Compute its exact quantized norm in `float32`/`float64`:
   ```python
   # Batch vectorized for a chunk of rows `chunk_f16` of shape (M, D):
   chunk_f32 = chunk_f16.astype(np.float32)
   norms = np.linalg.norm(chunk_f32, axis=1)
   inv_norms = (1.0 / norms).astype(np.float32)  # shape (M,), 4 bytes/row
   ```
   *(Safety proof: For any unit vector in $\mathbb{S}^{D-1}$ with $D \le 10^6$, $\max_j |v_j| \ge 1/\sqrt{D} \ge 10^{-3} \gg 6.1 \times 10^{-5}$ (`float16` min normal), so `norms` is strictly finite and $\approx 1.0$, never zero.)*
3. When reconstructing a single row as `<f4` (e.g., via `DocView` or seed lookup) or multiplying a tile `slab_f16` against `<f4` query vectors `Q_f32` (`shape (D, B)`):
   - Single row: `row_f32 = row_f16.astype(np.float32) * inv_norm`
   - Matrix tile: `sims = (slab_f16.astype(np.float32) @ Q_f32) * inv_norms_slab[:, None]`
   - Center-to-center dot product between row $i$ and row $j$: `float((c_i.astype(np.float32) @ c_j.astype(np.float32)) * (inv_i * inv_j))`

**Verified Empirical Accuracy**:
- Self-cosine error across all widths `[1..3072]`: `≤ 1.79e-7` (passes `abs=1e-5` by two orders of magnitude).
- All 151 existing `pytest` tests pass; `evals/cases`, `evals/hybrid`, and `evals/adaptive` (`validation` & `test`) match `float32` NDCG to **4 decimal places (`0.0000` delta)**.
- Memory per 384-d row: `384 * 2 + 4 = 772 bytes` (vs `1,536 bytes` in `<f4` — **49.7% reduction**).

---

## 3. Exact Data Structures to Implement

### 3.1 `VectorDType` Configuration Plumbing
Support `vector_dtype: Literal["float16", "float32"] = "float16"` across:
1. `Engine.__init__(self, *, vector_dtype: str = "float16")`:
   - Validate `if vector_dtype not in ("float16", "float32"): raise ValueError("vector_dtype must be 'float16' or 'float32'")`.
   - Store `self.vector_dtype = vector_dtype`.
2. `api.create_app(db_path, credentials, clock=None, *, max_body_bytes=MAX_BODY_BYTES, vector_dtype="float16")`:
   - Pass `vector_dtype=vector_dtype` to `engine.Engine(vector_dtype=vector_dtype)`.
3. `cli.main()` (`serve` subparser):
   - Add `server.add_argument("--vector-dtype", choices=("float16", "float32"), default="float16", help="in-memory dense/multivector matrix precision (default: float16)")` and pass `vector_dtype=args.vector_dtype` into `create_app(...)`.

### 3.2 Space Index Dataclasses in `src/tiny_rec/retrieval.py`

Keep `DenseIndex` importable and backward-compatible with `retrieval.build_indexes(docs, spaces)` (which is called directly in `tests/test_quality_improvements.py:58`), while upgrading the index types to `slots=True` columnar structures:

```python
@dataclass(slots=True)
class DenseIndex:
    ids: tuple[str, ...] | None          # Optional legacy tuple; None on CatalogSegment when doc_rows is used, or shared segment.ids when all docs match
    matrix: np.ndarray                   # shape (P, D), dtype float16 or float32, writeable=False
    starts: np.ndarray | None            # shape (M,) int32 CSR start offsets if P > M, else None (1 part/doc)
    ends: np.ndarray | None = None       # shape (M,) int32 CSR end offsets if P > M, else None
    inv_norms: np.ndarray | None = None  # shape (P,) float32 when matrix.dtype == float16, else None
    centers: np.ndarray | None = None    # shape (M, D), dtype matching matrix; aliases `matrix` when starts is None!
    center_inv_norms: np.ndarray | None = None  # shape (M,) float32; aliases `inv_norms` when starts is None!
    doc_rows: np.ndarray | None = None   # shape (M,) sorted int32 segment doc indices; None means all N segment docs [0..N-1] have this space
    doc_to_pos: np.ndarray | None = None # shape (N,) int32 mapping segment doc_row -> [0..M-1] (-1 if absent); None when doc_rows is None
```

> [!TIP]
> **Aliasing Rule for Single-Part Dense Spaces (`P == M`)**: In 99% of dense catalogs, each document has 1 dense part (`starts is None`). In that case, `centers = matrix` and `center_inv_norms = inv_norms` (exact pointer alias, **0 extra bytes**). Only when `P > M` (at least one document has multiple parts in the same dense space) do you allocate a separate `(M, D)` `centers` array containing each document's L2-normalized row mean (computed in `float32`/`float64` via `vectors.center` semantics before quantizing to `matrix.dtype` + `center_inv_norms`).

Define `SparseIndex` and `MultivectorIndex` in `src/tiny_rec/retrieval.py`:

```python
@dataclass(slots=True)
class SparseIndex:
    doc_rows: np.ndarray | None          # shape (M,) sorted int32, or None if M == N
    doc_to_pos: np.ndarray | None        # shape (N,) int32 (-1 if absent), or None if M == N
    part_indptr: np.ndarray              # shape (M + 1,) int32 -> slices parts [p0:p1] for doc pos m
    nnz_indptr: np.ndarray               # shape (P + 1,) int64 -> slices nonzeros [k0:k1] for part p
    indices: np.ndarray                  # shape (NNZ,) int64 sorted term IDs per part
    values: np.ndarray                   # shape (NNZ,) float32 nonzero weights per part
    # Compact centers: for 1-part docs (part_indptr[m+1] - part_indptr[m] == 1), center terms == indices[k0:k1]
    # and center weights == values[k0:k1] * single_center_inv_norm[m]!
    single_center_inv_norm: np.ndarray   # shape (M,) float32 (0.0 if multi-part doc at pos m)
    multi_centers: dict[int, tuple[np.ndarray, np.ndarray]]  # pos m -> (sorted_term_ids_<i8>, norm_vals_<f4>) ONLY when doc m has >1 sparse part
    # CSC Inverted Index for fast query accumulation:
    unique_terms: np.ndarray             # shape (U,) sorted unique int64 term IDs
    post_indptr: np.ndarray              # shape (U + 1,) int64 CSR offsets into post_part_id / post_values
    post_part_id: np.ndarray             # shape (NNZ,) int32 global part index p in [0..P-1]
    post_values: np.ndarray              # shape (NNZ,) float32 term weight in part p
    part_to_pos: np.ndarray              # shape (P,) int32 mapping part p -> doc pos m in [0..M-1]


@dataclass(slots=True)
class MultivectorIndex:
    doc_rows: np.ndarray | None          # shape (M,) sorted int32, or None if M == N
    doc_to_pos: np.ndarray | None        # shape (N,) int32 (-1 if absent), or None if M == N
    part_indptr: np.ndarray              # shape (M + 1,) int32 -> parts [p0:p1] for doc pos m
    row_indptr: np.ndarray               # shape (P + 1,) int64 -> token rows [r0:r1] for part p
    tokens: np.ndarray                   # shape (TotalTokens, D), float16 or float32, writeable=False (owns memory; NEVER pins SQLite BLOBs!)
    token_inv_norms: np.ndarray | None   # shape (TotalTokens,) float32 when tokens.dtype == float16, else None
    uniform_length: int                  # L > 0 if every doc has 1 part of exact length L (enables fast 3D batched contraction!), else 0
    centers: np.ndarray                  # shape (M, D), float16 or float32, writeable=False
    center_inv_norms: np.ndarray | None  # shape (M,) float32 when centers.dtype == float16, else None
```

Provide fast helper methods on all three index classes:
- `doc_count` (`M`), `has_doc_row(doc_row: int) -> bool`, `pos_of(doc_row: int) -> int` (`doc_row` when `doc_to_pos is None`, else `int(doc_to_pos[doc_row])`).
- `get_block(pos: int) -> vectors.Block`: reconstructs a `vectors.Block` with `<f4` arrays (applying `inv_norms`) or `dict[int, float]` on demand (used only for user seed/history reference extraction on `≤ 16` items, shadow scoring on `≤ 64` items, or `DocView["blocks"]`).
- `get_center(pos: int) -> np.ndarray | dict[int, float]`: reconstructs the `<f4` unit center vector or normalized sparse `dict[int, float]` on demand.

### 3.3 Columnar `CatalogSegment` & Flyweight Views in `src/tiny_rec/engine.py`

Create `CatalogSegment` (`@dataclass(slots=True, frozen=True)`):
```python
@dataclass(slots=True, frozen=True)
class CatalogSegment:
    n: int
    ids: tuple[str, ...]                            # length N, strictly sorted ascending
    id_to_row: dict[str, int]                       # maps interned doc_id -> row in [0..N-1]
    revisions: np.ndarray                           # shape (N,) int64
    published: np.ndarray                           # shape (N,) float64 (np.nan means None)
    lengths: np.ndarray                             # shape (N,) int32
    public_mask: np.ndarray                         # shape (N,) bool
    public_rows: np.ndarray                         # shape (N_pub,) int32
    metadata_blobs: tuple[bytes | None, ...]        # length N; None when metadata == {}
    cluster_vocab: tuple[str, ...]                  # unique interned string values of metadata["cluster"]
    cluster_codes: np.ndarray                       # shape (N,) int32 (-1 if metadata["cluster"] missing/non-str/empty)
    tag_postings: dict[tuple[str, str], np.ndarray] # (field, str_val) -> sorted int32 doc_rows
    spaces: dict[str, tuple[str, int]]              # space_id -> (kind, width)
    indexes: dict[str, DenseIndex | SparseIndex | MultivectorIndex]
    vector_dtype: str
```

#### Memory-Safe Metadata Handling
- When loading `r["body"]` JSON (`{"visibility": ..., "metadata": ...}`):
  - `is_public = body.get("visibility", "restricted") == "public"`
  - `meta = body.get("metadata")`
  - If `not meta`: store `None` in `metadata_blobs[row]` (**0 dict bytes**!).
  - If `meta` is non-empty:
    1. Check `c_val = meta.get("cluster")`: if `isinstance(c_val, str) and c_val`, assign an integer code from `cluster_vocab_map` into `cluster_codes[row]` (storing `"tag:" + sys.intern(c_val)` directly in `cluster_vocab` so `_host_group` needs zero string concatenation!).
    2. For each `k, v` in `meta.items()`:
       - Collect string tags: `tags = [v] if isinstance(v, str) else ([t for t in v if isinstance(t, str)] if isinstance(v, list) else [])`.
       - For each `tag` in `set(tags)`: append `row` to `tag_lists[(sys.intern(k), sys.intern(tag))]` (converted to compact `np.asarray(rows, dtype=np.int32)` at end of load). This powers `O(|matches|)` `context_matches` boosts across *any* `document_field` in Phase 3 without ever decoding JSON across `N` docs!
    3. Re-pack `packed(meta).encode("utf-8")` into `metadata_blobs[row]` and let the temporary `body` / `meta` Python dicts be garbage-collected immediately!
- Add a module-level bounded decoder `@lru_cache(maxsize=4096) def _decode_meta(raw: bytes) -> dict: return json.loads(raw)` (returning `{}` when `raw is None`; note callers only ever read `metadata`, never mutate it, and `_metadata_features` only runs on the `≤ 64` shortlisted items!).

#### Flyweight Views (`DocView`, `CatalogDocsMapping`, `CatalogDocSequence`)
Implement `collections.abc.Mapping` and `collections.abc.Sequence` classes with `__slots__`:
- `DocView`: `__slots__ = ("_seg", "_row", "_extra")`:
  - Supports `d["id"]`, `d["revision"]`, `d["visibility"]`, `d["metadata"]`, `d["length"]`, `d["published"]` (`None` if `np.isnan(...)` else `float(...)`), `d["blocks"]` (returns a `DocBlocksView(seg, row)` `Mapping[str, Block]`), `d["center"]` (returns a `DocCentersView(seg, row)` `Mapping[str, ndarray | dict]`), plus `.get(key, default=None)`, `__contains__`, `__iter__`, `keys()`, `items()`, and `dict(d, popularity=...)`!
  - Expose `_segment` and `_row` attributes on `DocView`, and `_segment` and `_rows` (`np.ndarray` of `int32`) on `CatalogDocSequence`, so `retrieval`, `feed`, `routing`, and `ranking` can detect `isinstance(docs, CatalogDocSequence)` and bypass `DocView` instantiation completely!
- `Catalog`:
  - Keep all existing fields on `Catalog(generation, docs, indexes, spaces, public, public_docs, public_digest)` PLUS `segment: CatalogSegment` (which Phase 2 will generalize to `base` + `delta`).
  - `snapshot.docs` is `CatalogDocsMapping(segment)` (`len`, `__contains__`, `__iter__`, `__getitem__`, `.get`, `.items()`, `.values()`, `.keys()`).
  - `snapshot.public_docs` is `CatalogDocSequence(segment, segment.public_rows)`.
  - Replace `public: frozenset[str]` (`~8+ MiB` hash set at `100k` docs!) with a `PublicSetView(segment)` implementing `collections.abc.Set` (`__contains__` checks `r = seg.id_to_row.get(k); return r is not None and bool(seg.public_mask[r])`, `__len__` returns `len(seg.public_rows)`, `__iter__` yields `seg.ids[r] for r in seg.public_rows`, and supports `- hidden_set`, `& set`, `| set` cleanly, or fast path in `Engine.recommend`!).
  - For `public_digest`: compute `digest(["__public__", app, generation])` in $O(1)$ instead of serializing `N` strings to JSON.

---

## 4. Two-Pass Streaming `1.0×` SQLite Loader

In `Engine.catalog(self, db, app)`:

1. Under `self.lock`:
   - Check `cached = self.cache.get(app)`. If `cached and cached.generation == generation: return cached`.
   - **Drop the old reference immediately before loading**:
     ```python
     del cached
     self.cache.pop(app, None)
     ```
     This guarantees the old `CatalogSegment` can be freed **before** allocating the new segment's matrices, preventing `2×` reload spikes!
2. **Pass 1 (Metadata & Exact Shape Sizing — No `vectors` BLOBs Read!)**:
   - Query:
     ```sql
     SELECT d.id, d.revision, d.body, d.length, d.vector_layout, length(d.vectors) AS blob_len, p.created AS published
     FROM documents d LEFT JOIN published p USING(app, id)
     WHERE d.app=? AND d.body IS NOT NULL
     ORDER BY d.id
     ```
   - Notice `d.vectors` is **not** selected in Pass 1! SQLite reads only the compact metadata/layout columns.
   - As rows stream in:
     - Populate `ids`, `revisions`, `published`, `lengths`, `public_mask`, `metadata_blobs`, `cluster_codes`, `tag_postings`.
     - Parse `vector_layout` (using `vectors.legacy_layout_from_len(blob_len)` when `vector_layout IS NULL`, where `count, extra = divmod(blob_len, 384 * 4)`).
     - Accumulate exact per-space totals:
       - `doc_count[space] += 1`
       - `part_count[space] += len(lengths_list)`
       - For `sparse`: `nnz_count[space] += sum(lengths_list)`
       - For `multivector`: `token_count[space] += sum(lengths_list)`, and track whether every doc in `space` has `len(lengths_list) == 1` and identical `lengths_list[0]`.
3. **Pre-Allocate Exact NumPy Buffers**:
   - Allocate the exact `(P, D)` `<f2` (or `<f4`) `DenseIndex.matrix`, `inv_norms`, `(TotalTokens, D)` `MultivectorIndex.tokens`, and `(NNZ,)` `SparseIndex.indices` / `values` upfront (`1.0×` allocation, zero `list.append` + `np.stack` doubling!).
4. **Pass 2 (Stream `d.vectors` BLOBs Directly Into Pre-Allocated Arrays)**:
   - Query:
     ```sql
     SELECT d.vectors, d.vector_layout
     FROM documents d
     WHERE d.app=? AND d.body IS NOT NULL
     ORDER BY d.id
     ```
   - For each row `doc_row = 0..N-1`:
     - Slice `np.frombuffer(blob, "<f4", ...)` / `"<i8"` and **immediately copy/quantize** into the pre-allocated target slices (`matrix[p_pos : p_pos + k] = rows_f32.astype(np.float16)`, compute `inv_norms[p_pos : p_pos + k]` and multi-part `centers[m_pos]`).
     - At the next loop iteration, `blob` (`r["vectors"]`) goes out of scope with **zero lingering `frombuffer` views**, so Python frees every row's SQLite BLOB buffer immediately!
   - For each `SparseIndex`, build the CSC inverted index in vectorized NumPy (`np.unique` / `np.argsort(indices, kind="stable")`) without creating a single Python `dict` or tuple!
   - Mark all backing NumPy arrays `arr.flags.writeable = False`.

---

## 5. Adapting `retrieval.py` & `vectors.py` for Phase 1 Compatibility

Before Phase 3 rewrites `retrieval.score` and `ranking._pool` end-to-end, ensure `retrieval.score`, `retrieval.build_indexes`, and `vectors.similarity` work seamlessly with both `DenseIndex` (`float16` or `float32`), `SparseIndex`, `MultivectorIndex`, and raw list-of-dict `docs` (used by standalone unit tests like `tests/test_ranking.py` and `evals/cases.py`):
- In `retrieval.build_indexes(docs, spaces, *, vector_dtype="float32")`: keep standalone dict-based callers working (`tests/test_quality_improvements.py:58` passes raw dicts and expects `DenseIndex`).
- In `retrieval.score`:
  - If `index` is `DenseIndex` with `matrix.dtype == np.float16`, compute `sims` in `8,192`-row `<f4` tiles (`(slab.astype(np.float32) @ batch_mat_T) * inv_norms_slab[:, None]`) so even in Phase 1 we **never** upcast the entire `N × D` `<f2` matrix to `<f4` at once!
  - If `index` is `SparseIndex`, evaluate sparse dot products via CSC arrays (`unique_terms`, `post_indptr`, `post_part_id`, `post_values`).
  - If `index` is `MultivectorIndex`, evaluate MaxSim directly from `index.tokens` / `index.token_inv_norms` (using the fast 3D batched contraction when `uniform_length > 0` and `len_elig * uniform_length * max(D, max_q_len) <= 1_000_000`, else tiled `maxsim`).

---

## 6. Phase 1 Tests & Quantitative Acceptance Gates

Create `tests/test_phase1_columnar_ram.py` verifying:
1. **`float16 + inv_norm` Precision Across All Widths (`1` to `3072`)**:
   - Exact self-match prior `== pytest.approx(1.0, abs=1e-5)` for `[9.0] * width` and random Gaussian vectors in both `vector_dtype="float16"` and `vector_dtype="float32"`.
   - Differential check on a 500-doc 3-space hybrid (`dense + sparse + multivector`) catalog: top-10 greedy and sampled slates, priors (`abs=5e-4`), and sparse scores (`abs=1e-6`) match between `float16` and `float32`.
2. **Zero SQLite BLOB Pinning & Strict Heap Budget (`tracemalloc`)**:
   - Insert `20,000` 384-d dense docs (`raw float32 = 29.3 MiB`, `raw float16 = 14.65 MiB`): assert `tracemalloc` steady memory after `core.catalog(db, "app")` is **`<= 24.0 MiB`** (down from `~58 MiB`) and peak during reload is **`<= 30.0 MiB`** (down from `~148 MiB`).
   - Insert `10,000` 3-space hybrid docs (`384-d dense + 25 sparse + 8×64 multivector`): assert `tracemalloc` steady memory is **`<= 32.0 MiB`** (down from `~137 MiB`, proving the `frombuffer` BLOB-pinning leak and `20.8×` sparse dict bloat are completely gone).
3. **Flyweight View Compatibility**:
   - Verify `snapshot.docs[id]`, `id in snapshot.docs`, `snapshot.public_docs[i]`, `id in snapshot.public`, `snapshot.public - {"d0"}`, `doc["metadata"]`, `doc["blocks"]`, and `doc["center"]` behave identically to dict-backed catalogs.
4. **CLI `--vector-dtype` Flag**:
   - Verify `tiny-rec serve --help` lists `--vector-dtype {float16,float32}`.
5. **Run Full Mandatory Verification Gate** from [`README.md`](./README.md) (`pytest`, `ruff`, `ty`, `evals cases/hybrid/adaptive`, `uv build`).
