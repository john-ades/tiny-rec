# Phase 6: Zero-Dependency Spherical `IVF-Flat` Partitioned Index for $1.5 \times 10^5 \to 2 \times 10^6+$ Items

## 1. Objective & Scope

Keep single-request p50 latency in the **`~8–20 ms`** window even when a single tenant's catalog scales from $1.5 \times 10^5$ up to **$10^6\text{--}2 \times 10^6+$ items** (`736 MiB – 1.5 GiB` of `<f2 + inv_norm` vectors), **without adding external C++/Rust ANN dependencies** and **with `< 1.5%` extra RAM overhead**.

At $N = 1,000,000$ 384-d items, an exhaustive scan reads `768 MiB` of `<f2` vectors from DRAM on every request (`~25–45 ms` of raw memory bandwidth, saturating memory channels under concurrent threads). By physically grouping single-part `DenseIndex.matrix` rows by $K \approx \sqrt{M}$ spherical centroids (**`SphericalIVF`**), `cascade` mode reads only `~6–10%` of contiguous `<f2` memory slabs while preserving:
1. **Unbiased global 30th-percentile cone calibration** (via a pre-indexed `4,096`-row uniform eligible sketch).
2. **Multi-interest hobby recall** (probing top centroids **independently per positive reference**, never collapsing hobbies into an average centroid).
3. **Zero dislike leakage** (probing top centroids **for every negative dislike reference** so disliked twins never escape repulsion by sitting in unprobed clusters).
4. **MMR discovery & cluster diversity** (including deterministic background centroids so `unexpected` discovery slots and `diverse` round-robin cluster leaders never starve).
5. **100% exact fallback** whenever `M < ivf_min_docs` (`default 150_000`), `n_elig <= 16_384` (narrow `allowlist`), or `options.retrieval_mode == "exact"`.

### Files to Modify / Create
- **Modify**: `src/tiny_rec/retrieval.py`, `src/tiny_rec/engine.py`, `src/tiny_rec/api.py`, `src/tiny_rec/cli.py`, `evals/bench.py`
- **Create**: `tests/test_phase6_ivf_scale.py`

---

## 2. Exact `SphericalIVF` Data Structure & Zero-Duplication Layout

### 2.1 Memory Budget (`< 1.5%` Overhead, Zero Vector Duplication)
Never store a second copy of the vector matrix! Instead, when building a `CatalogSegment` for a single-part `DenseIndex` (`starts is None`) whose document count satisfies `M >= ivf_min_docs` (`default 150_000`; configurable via `Engine(..., ivf_min_docs=150_000)` and `tiny-rec serve --ivf-min-docs 150000`):

```python
@dataclass(slots=True, frozen=True)
class SphericalIVF:
    centroids: np.ndarray       # shape (K, D), float32 unit vectors (1.5 MiB at K=1000, D=384)
    list_indptr: np.ndarray     # shape (K + 1,) int32 -> contiguous slices in DenseIndex.matrix!
    pos_to_doc_row: np.ndarray  # shape (M,) int32 mapping ivf_pos -> segment doc_row (sorted within each cluster)
    sketch_pos: np.ndarray      # shape (<= 4096,) int32 uniform sample of ivf_pos for unbiased 30th-pct cone baseline
```

On `DenseIndex`:
- Add `ivf: SphericalIVF | None = None`.
- Physically order `DenseIndex.matrix` (`<f2` or `<f4`, shape `(M, D)`) and `DenseIndex.inv_norms` (`<f4`, shape `(M,)`) by `(cluster_id, doc_row)`!
- Set `DenseIndex.doc_to_pos` (`shape (N,)`, `int32`) so `doc_to_pos[doc_row] == ivf_pos` (`-1` if document lacks this space)!
- **Result**:
  - `DenseIndex.get_block(pos)` and `DenseIndex.get_center(pos)` still index `matrix[pos]` in **`O(1)`** via `pos = index.pos_of(doc_row)`!
  - Every IVF cluster $c \in \{0, \dots, K - 1\}$ occupies **one contiguous memory slice** `matrix[list_indptr[c] : list_indptr[c + 1]]`!
  - Total extra RAM at $M = 1,000,000, D = 384, K = 1000$: `1.46 MiB` (`centroids`) + `3.81 MiB` (`pos_to_doc_row`) + `3.81 MiB` (`doc_to_pos`, already present if `M < N`) + `16 KiB` (`sketch_pos`) = **`~5.3–9.1 MiB` (`~0.7%–1.2%` of vector RAM)**!

---

## 3. Fast Deterministic Spherical K-Means Build (`< 300 ms` at `250k` Docs)

Implement `_build_spherical_ivf(matrix, inv_norms, doc_rows, n_segment_docs)` in `src/tiny_rec/retrieval.py`:

1. **Centroid Count & Training Sample**:
   - $K = \min(2048, \max(32, int(\sqrt{M})))$.
   - Stride sample `S = min(M, max(8192, 32 * K))` evenly-spaced rows from `matrix` (`sample_idx = np.linspace(0, M - 1, S, dtype=np.int32)`), upcast those `S` rows once to unit `float32` (`train_f32`, e.g. `32,000 × 384 × 4 = 46.9 MiB` temporary during load, freed before returning!).
2. **Deterministic Initialization & 12 Lloyd Spherical Iterations**:
   - Seed `rng = np.random.default_rng(17)`.
   - Pick `K` distinct initial rows `init_idx = rng.choice(S, size=K, replace=False)` -> `centroids = train_f32[init_idx].copy()`.
   - Run `12` iterations (vectorized BLAS `SGEMM`):
     ```python
     for _ in range(12):
         # Assign sample in 8192-row chunks so temporary (chunk, K) stays < 64 MiB:
         assign = np.empty(S, dtype=np.int32)
         for s0 in range(0, S, 8192):
             s1 = min(S, s0 + 8192)
             assign[s0:s1] = (train_f32[s0:s1] @ centroids.T).argmax(axis=1)
         counts = np.bincount(assign, minlength=K)
         sums = np.zeros((K, D), dtype=np.float32)
         # Fast cluster sum via sparse/one-hot or grouped accumulation:
         np.add.at(sums, assign, train_f32)
         nonempty = counts > 0
         norms = np.linalg.norm(sums[nonempty], axis=1, keepdims=True)
         valid = (norms[:, 0] > 1e-12)
         # Update non-degenerate centroids; empty clusters retain their previous unit centroid
         updated = sums[nonempty][valid] / norms[valid]
         idx_nonempty = np.flatnonzero(nonempty)[valid]
         centroids[idx_nonempty] = updated
     del train_f32
     ```
3. **Full-Segment Assignment & In-Place/Chunked Permutation**:
   - Assign all `M` rows in `8,192`-row `<f2 → <f4` tiles: `labels[t0:t1] = (tile_f32 @ centroids.T).argmax(axis=1)` (`int32`).
   - `perm = np.argsort(labels, kind="stable").astype(np.int32)` (`kind="stable"` guarantees `pos_to_doc_row` within every cluster $c$ is strictly sorted ascending!).
   - `list_indptr = np.zeros(K + 1, dtype=np.int32)`
   - `list_indptr[1:] = np.cumsum(np.bincount(labels, minlength=K), dtype=np.int32)`
   - Reorder `matrix = matrix[perm]` (`matrix.flags.writeable = False`), `inv_norms = inv_norms[perm]` (if `<f2`), `centers = matrix`, `center_inv_norms = inv_norms`.
   - Build `pos_to_doc_row = (doc_rows[perm] if doc_rows is not None else perm).astype(np.int32)`.
   - Build `doc_to_pos = np.full(n_segment_docs, -1, dtype=np.int32)` and set `doc_to_pos[pos_to_doc_row] = np.arange(M, dtype=np.int32)`.
   - Build uniform background cone sketch: pick up to `4,096` evenly spaced **document order** indices `sketch_docs = np.linspace(0, M - 1, min(M, 4096), dtype=np.int32)` mapped through `inv_perm` (`inv_perm[sketch_docs]`) so the sketch uniformly spans the original document ID order!

---

## 4. Quality-Guarded `SphericalIVF` Query Execution

### 4.1 When to Use IVF vs. Exact Tiled Scan
In `retrieval.rank_scores` / `retrieval.score` for a `DenseIndex` with `index.ivf is not None`:
- **Use Exact Tiled Scan (Phase 3)** whenever ANY of the following holds:
  1. `options.retrieval_mode == "exact"` (`openapi.yaml` contract: `"exact"` always forces exhaustive 100% scoring!).
  2. `n_elig <= max(16_384, ivf_min_docs // 8)` (narrow `allowlist`s are already `< 1.5 ms` exact!).
  3. `not refs` (no reference vectors to score).
- **Otherwise (`options.retrieval_mode == "cascade"` — the default — and `n_elig > max(16_384, ivf_min_docs // 8)`)**: execute `SphericalIVF` probing!

### 4.2 The Four Quality Invariants of `SphericalIVF` Probing

1. **Invariant A — Unbiased Global 30th-Percentile Cone Baseline (`sketch_pos`)**:
   - **Never** compute the 30th-percentile baseline `base` on the top probed IVF clusters (top clusters have artificially high cosine similarity and would inflate `base`, crushing calibrated scores!).
   - Filter `sketch = ivf.sketch_pos[elig_ivf_mask[ivf.sketch_pos]]` (if `< 128` sketch items pass `elig_ivf_mask`, fall back to `elig_ivf_pos[:: max(1, n_elig // 4096)]`).
   - Score `sketch` (`<= 4,096` rows, `< 0.2 ms`) against each reference batch and compute `base = np.minimum(0.78, np.quantile(sketch_sims, 0.30, axis=0))` (when `n_elig >= 8`, else `0.0`).
2. **Invariant B — Independent Per-Reference Multi-Interest Probing**:
   - Let `nprobe_ref = min(K, max(24, int(math.ceil(0.08 * K))))`.
   - For all positive references `Q_pos` (`shape (R_pos, D)`): compute `c_pos = ivf.centroids @ Q_pos.T` (`shape (K, R_pos)`, `< 0.05 ms`).
   - Initialize `probe_mask = np.zeros(K, dtype=bool)`.
   - For **each** column $r \in \{0, \dots, R_{\text{pos}} - 1\}$ independently:
     - Mark the top `nprobe_ref` centroids of `c_pos[:, r]` (`np.argpartition(-c_pos[:, r], nprobe_ref)[:nprobe_ref]`) `True` in `probe_mask`.
     - *Why per-column*: A secondary hobby with weight `0.70` gets its own dedicated `nprobe_ref` centroids even when a primary hobby with weight `1.0` dominates 10× more items!
3. **Invariant C — Negative-Dislike Neighborhood Probing (Zero Dislike Leakage)**:
   - For all negative references `Q_neg` (`shape (R_neg, D)`): compute `c_neg = ivf.centroids @ Q_neg.T` (`shape (K, R_neg)`).
   - Let `nprobe_neg = min(K, max(12, nprobe_ref // 2))`.
   - For **each** negative reference column $r$:
     - Mark its **top `nprobe_neg` closest centroids** `True` in `probe_mask` (guaranteeing every twin of a disliked item is scored and receives its negative penalty `< 0`, rather than defaulting to `0.0` outside `Signal.indices`!).
     - If `R_pos == 0` (user *only* has negative dislikes and zero positive interests!), also mark the **bottom `nprobe_ref` least-similar centroids** (`np.argpartition(c_neg.max(axis=1), nprobe_ref)[:nprobe_ref]`) `True` so non-disliked items are proposed!
4. **Invariant D — Exploration Reserve & Selectivity Auto-Expansion**:
   - Always mark `nprobe_bg = min(K, max(8, K // 32))` evenly spaced background centroids (`np.linspace(0, K - 1, nprobe_bg, dtype=np.int32)`) `True` in `probe_mask` so `unexpected` MMR discovery candidates and `diverse` round-robin cluster leaders are always available.
   - **Selectivity Guard**: Count eligible rows inside `probe_mask`. Let `min_target = min(n_elig, max(4096, budget * 32))`. While `probed_elig_count < min_target` and `not probe_mask.all()`: double `nprobe_ref` (adding next-ranked centroids from `c_pos` / background) until `probed_elig_count >= min_target`!

### 4.3 Contiguous Slab Evaluation & Sorted `Signal.indices` Contract

> [!IMPORTANT]
> **`Signal.indices` Sorting Contract**: `retrieval.fuse()` and `retrieval.evidence()` (`np.searchsorted(s.indices, indices)`) require `Signal.indices` to contain **strictly ascending indices into the request's `docs` (`0 .. n_elig - 1`)**!

1. For each selected cluster `c` in `np.flatnonzero(probe_mask)`:
   - Slice `[p0, p1) = ivf.list_indptr[c], ivf.list_indptr[c + 1]`.
   - Filter by `elig_ivf_mask[p0:p1]` (skipping filtering when all `M` docs are eligible!).
   - Score those contiguous `<f2` slabs in `8,192`-row L2 tiles against `pos_refs` and `neg_refs` using the **unbiased `base`** from Invariant A (plus any live `Delta` segment rows from Phase 2, which are **always** scored exhaustively since `N_delta <= 512`!).
2. Map each scored `ivf_pos` back to its `elig_idx` (`0 .. n_elig - 1`):
   - When `eligible == public == all N segment docs`: `elig_idx == ivf.pos_to_doc_row[ivf_pos]` (`O(1)` array lookup!).
   - When `eligible` is a subset (`elig_doc_rows` sorted): `elig_idx = np.searchsorted(elig_doc_rows, doc_row)`.
3. Sort the `n_probed` (`<< N`) outputs by `order_idx = np.argsort(probed_elig_idx)` so `Signal.indices = probed_elig_idx[order_idx]` is strictly ascending, and return `Signal("dense", Signal.indices, raw[order_idx], strongest[order_idx], positive[order_idx], penalty[order_idx])`!
   - Notice `audit["retrieval"]["scored"][space]` (`len(sig.indices)`) automatically and transparently reports the exact number of vectors scored by IVF + Delta!

---

## 5. Benchmark Harness Enhancement (`evals/bench.py`)

In `evals/bench.py`:
- Add an optional `--fast-load` (or use batch direct `Engine.document` / SQLite transaction batching when `documents >= 25_000` if `--fast-load` is passed, keeping default HTTP `PUT` indexing unchanged when `--fast-load` is omitted) and `--ivf-min-docs` CLI option on `python -m evals bench` so operators can benchmark `100,000` to `1,000,000` documents in seconds from the CLI without waiting 30 minutes for `1,000,000` single-doc HTTP `PUT` calls.

---

## 6. Phase 6 Tests & Quantitative Acceptance Gates

Create `tests/test_phase6_ivf_scale.py` verifying:
1. **Recall, Multi-Interest, Dislike Repulsion & `exact` Mode Parity (`ivf_min_docs=256`, `N=4,000`)**:
   - Build a `4,000`-doc anisotropic 384-d catalog (`30` semantic clusters + planted twins + explicit dislikes) on `Engine(ivf_min_docs=256)`.
   - Verify `retrieval_mode: "exact"` matches an `Engine(ivf_min_docs=10**9)` exhaustive scan **100.00% identically** (`priors`, `candidates`, `slots`, `scored == 4000`).
   - Verify `retrieval_mode: "cascade"` (`SphericalIVF` active, `scored < 4000`):
     - Single-interest and 3-hobby multi-interest queries achieve **`>= 0.99` top-10 recall** and **`>= 0.98` top-64 candidate recall** against exhaustive `exact` mode!
     - Explicit dislikes (`weight = -1.0`, both with and without positive hobbies, and with `control: "hide"`): planted twin of disliked item receives `prior < -0.7` and **never** leaks into returned top-10 slates (`0` dislike leaks across `30` seeds!).
     - Discovery (`intent == "discovery"`) and `diverse: true` cluster coverage (`100%`) match `exact` mode.
     - Narrow `allowlist` (`50` items) automatically bypasses IVF and scores all `50` items exact.
     - Base + Delta (Phase 2): newly added `delta` document (`revision=1`) matching a query is found immediately at rank 0 even before compaction rebuilds `SphericalIVF`!
2. **Large-Scale `250,000`-Document Latency & RAM Gate**:
   - Bulk-load `250,000` 384-d documents into a temporary SQLite DB with `Engine(vector_dtype="float16", ivf_min_docs=150_000)`:
     - Assert steady-state `tracemalloc` catalog heap is **`<= 275 MiB`** (`~1.1 KB/doc` total including `SphericalIVF`, down from `~720 MiB` pre-plan — **`>62%` RAM reduction**).
     - Assert warm `recommend` (16-ref returning multi-interest user + 1 hidden item) p50 engine latency is **`< 25.0 ms`** (well inside Tiny Rec's `38.0 ms` adaptive trial p95 guardrail!).
3. **Run Full Mandatory Verification Gate** from [`README.md`](./README.md) (`pytest`, `ruff`, `ty`, `evals cases/hybrid/adaptive`, `uv build`).
