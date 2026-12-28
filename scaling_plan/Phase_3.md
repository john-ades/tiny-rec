# Phase 3: Zero-Copy Masked Retrieval, Tiled L2 Pooling, Exact `O(N)` Cone Quantile & Tie-Exact Vectorized `shortlist()`

## 1. Objective & Scope

Eliminate all per-request `O(N)` matrix copies, transient `float64` full-catalog allocations, `39 ms` `np.quantile` bottlenecks, and `40+ ms` pure-Python `O(N)` loops in `retrieval.py`, `ranking.py`, and `routing.py`—while producing **100% tie-break-exact shortlists, identical RNG consumption, and identical scores**.

After Phase 3:
- Hiding 1 or 1,000 items (or passing an `allowlist`) allocates **0 bytes** of full-catalog matrix copies (`250k` 16-ref + 1-hide scoring drops from `1,403 ms` → `< 35 ms`).
- Peak per-request temporary scratch memory is bounded to **`< 16 MiB` (`O(1)` in $N$)** even at $N = 1,000,000$ items.
- `shortlist()` runs in **`O(N)` C time (`< 2 ms` at `100k`, `< 4 ms` at `250k`)** instead of `40–110 ms` of Python Timsort + `dict.fromkeys`, with exact tie-breaking even when all $N$ items have identical scores (`0.0`).
- `routing.resolve()`, `context_matches`, and `prefer_unseen` recency adjustments run in **`O(1)` / `O(|matches|)` / `O(|seen|)`** instead of `O(N)` Python loops.

### Files to Modify / Create
- **Modify**: `src/tiny_rec/retrieval.py`, `src/tiny_rec/ranking.py`, `src/tiny_rec/routing.py`, `src/tiny_rec/engine.py`
- **Create**: `tests/test_phase3_vectorized_retrieval.py`

---

## 2. Exact Algorithms & Implementation Blueprints

### 2.1 `O(1)` Space Resolution in `src/tiny_rec/routing.py`

Currently, lines 46–51 of `routing.py` execute two `O(N)` Python loops over `docs` on every request when a catalog has non-dense spaces:
```python
if not any(s in dense and any(s in d["blocks"] for d in docs) for s in refs):
    return options, "fallback" if refs else "cold"
if len(dense) != len(spaces):
    usable = {s: 1.0 for d in docs for s in d["blocks"] if s in dense}
```

**Replacement**:
- Add a fast method on `CatalogDocSequence` (the columnar slice view representing `docs` for eligible rows):
  - `docs.present_spaces(candidate_spaces: Iterable[str]) -> set[str]`:
    - If `len(docs) == 0`: return `set()`.
    - For each `s` in `candidate_spaces`:
      - Look up `idx = segment.indexes.get(s)` (checking both `base` masked by `base_alive` and `delta` when `delta` is present).
      - If `idx.doc_rows is None` (`all` segment docs have space `s`): `s` is immediately present whenever `len(docs) > 0`! (`O(1)`!)
      - Else if `docs.is_public_full`: check if `np.any(segment.public_mask[idx.doc_rows])` (precompute `space_has_public: frozenset[str]` on `CatalogSegment` at load time so `public` requests are **`O(1)` set intersection**!).
      - Else (`allowlist` or `public - hidden`): check `any(idx.has_doc_row(r) for r in docs_rows)` via vectorized `idx.doc_to_pos[docs_rows] >= 0` (`< 0.05 ms`).
- Retain the existing `any(s in d["blocks"] for d in docs)` fallback ONLY when `docs` is a plain Python `list` of `dict`s (e.g., standalone unit tests).

---

### 2.2 Zero-Copy Tiled Dense Scoring (`TILE = 8192`) in `src/tiny_rec/retrieval.py`

1. **Delete the `O(N)` Tuple String Comparison & `np.stack` Fallback**:
   - Remove `and index.ids == tuple(docs[i]["id"] for i in indices)` in `retrieval.score()`.
2. **Distinguish `Signal.raw` vs. Post-Clamp Unit Similarity (`raw_s`)**:
   > [!IMPORTANT]
   > In `retrieval.score()`, `Signal.raw` (`raw`) MUST record the **pre-clamp, pre-saturation** maximum score (`sims.max(axis=1)` **before** `np.maximum(sims, 0.0)`, `sims / (1 + sims)`, or `sims / len(q)`). By contrast, `pos_raw_max` and `raw_s >= pos_raw_max[:, None]` in the negative attenuation loop compare the **post-clamp, post-saturation `[0, 1]` unit similarity** (`unit_sims`). Preserving this distinction is required by `tests/test_hybrid.py` (`raw == 18`, `raw == 2.0`) and `tests/test_quality_improvements.py`.
3. **Tiled `float16 → float32` L2-Cache BLAS Multiplication**:
   - Given `batch` (`B <= 32` references) with `<f4` query matrix `Q_T = np.stack([v for v, _ in batch]).astype(np.float32).T` (`shape (D, B)`):
   - Allocate output `sims = np.empty((n, B), dtype=np.float32)` (`n` = eligible count in this space; for `n = 250,000, B = 16`, `sims` is only `15.3 MiB`) and a single reusable tile buffer `tile_f32 = np.empty((min(8192, max_tile_parts), D), dtype=np.float32)` (`≤ 12 MiB`).
   - **Case A (`starts is None`, 1 part/doc — 99% of dense spaces)**:
     - If all `M` rows of `DenseIndex` are eligible (`n == M`):
       - Loop `for t0 in range(0, M, 8192): t1 = min(M, t0 + 8192)`:
         - If `matrix.dtype == np.float16`:
           `np.copyto(tile_f32[:t1 - t0], matrix[t0:t1], casting="unsafe")`
           `out = tile_f32[:t1 - t0] @ Q_T`
           `out *= inv_norms[t0:t1, None]`
           `sims[t0:t1] = out`
         - Else (`float32`):
           `sims[t0:t1] = matrix[t0:t1] @ Q_T`
     - If a subset `elig_pos` (`shape (n,)`, sorted `int32` indices into `0..M-1`) is eligible (`allowlist` or `public - hidden`):
       - Loop `for t0 in range(0, n, 8192): t1 = min(n, t0 + 8192)`:
         - `pos_chunk = elig_pos[t0:t1]`
         - Gather `slab = matrix[pos_chunk]` (`<= 8192 × D`, `< 6 MiB` in `<f2`!), upcast into `tile_f32[:t1 - t0]`, multiply `@ Q_T`, scale by `inv_norms[pos_chunk, None]` if `<f2`, and store into `sims[t0:t1]`!
         - Notice: **whether the user hid 1 item, hid 5,000 items, or passed a 500-item `allowlist`, we NEVER allocate or copy an `N × D` matrix!**
   - **Case B (`starts is not None`, multi-part dense docs)**:
     - Process doc chunks such that total parts in chunk `<= 8192`, multiply part slab `@ Q_T`, scale by `inv_norms`, and reduce per-document max via `np.maximum.reduceat(..., local_starts, axis=0)`.
   - **Case C (`Base + Delta` catalog from Phase 2)**:
     - Score `Base` eligible positions into `sims_base` and `Delta` eligible positions (`<= 512` rows) into `sims_delta`, placing them directly into `sims` via the precomputed merged positions (`base_out_idx`, `delta_out_idx`) **before** computing the 30th-percentile cone quantile so `base` reflects the exact full eligible set!

---

### 2.3 Exact `O(N)` Histogram-Refined 30th-Percentile Cone Quantile

At `N = 250,000` and `B = 16`, `np.quantile(sims, 0.30, axis=0)` takes `39.0 ms` (2.5× slower than BLAS `SGEMM`). Replace it for `n > 16_384` with an **exact `O(N)` 2048-bin histogram selection** that returns the **bit-identical IEEE-754 value** as `np.quantile(sims, 0.30, axis=0)` capped at `0.78`:

```python
def _cone_baseline_30(sims: np.ndarray) -> np.ndarray:
    """Return np.minimum(0.78, np.quantile(sims, 0.30, axis=0)) in O(N) exact time.
    Precondition: sims has values in [0.0, 1.0] and shape (n, B) with n >= 8.
    """
    n, b_cnt = sims.shape
    if n <= 16_384:
        return np.minimum(0.78, np.quantile(sims, 0.30, axis=0))

    v = 0.30 * (n - 1)
    lo = int(np.floor(v))
    hi = int(np.ceil(v))
    frac = v - lo
    # Map [0.0, 0.785) linearly into bins 0..2046; everything >= 0.785 goes to bin 2047.
    # Floating-point multiplication by a positive constant + truncation is monotonically
    # non-decreasing, so bin ordering strictly preserves float ordering.
    scale = np.float32(2047.0 / 0.785)
    out = np.empty(b_cnt, dtype=np.float64)
    for col_i in range(b_cnt):
        col = sims[:, col_i]
        bins = np.minimum(2047, (col * scale).astype(np.int32))
        counts = np.bincount(bins, minlength=2048)
        cum = np.cumsum(counts)
        bin_lo = int(np.searchsorted(cum, lo, side="right"))
        if bin_lo == 2047:
            # Order statistic lo is >= 0.785 > 0.78, so min(0.78, q) is guaranteed 0.78.
            out[col_i] = 0.78
            continue
        bin_hi = int(np.searchsorted(cum, hi, side="right"))
        mask = (bins == bin_lo) if bin_lo == bin_hi else ((bins >= bin_lo) & (bins <= bin_hi))
        sub = col[mask]
        offset = int(cum[bin_lo - 1]) if bin_lo > 0 else 0
        k0, k1 = lo - offset, hi - offset
        if k0 == k1:
            val = float(np.partition(sub, k0)[k0])
        else:
            part = np.partition(sub, (k0, k1))
            val = float(part[k0]) * (1.0 - frac) + float(part[k1]) * frac
        out[col_i] = min(0.78, val)
    return out
```

**Verification requirement**: In unit tests, assert `np.allclose(_cone_baseline_30(sims), np.minimum(0.78, np.quantile(sims, 0.30, axis=0)), atol=0.0, rtol=0.0)` across random uniform, Gaussian-cone, all-zeros, all-ones, and discrete-tie distributions for `n = 20_000` and `n = 100_000`!

---

### 2.4 Tiled `8,192`-Row `float64` Temperature-Gated Pooling & Repulsion

Once `sims` (`shape (n, B)`, `float32`, clamped to `[0, 1]`) and `base` (`shape (B,)`, `float64`) are computed for a 32-reference batch:
- Allocate the 1D per-document accumulators (`best`, `pmax`, `gate_sum`, `gate_val`, `penalty`, `neg_adj_max` as 1D `float64` arrays of length `n`, and `pos_raw_max` as 1D `float32` of length `n`).
- Process the batch update in **`TILE = 8192` row slices** (`for r0 in range(0, n, 8192): r1 = min(n, r0 + 8192)`):
  - Upcast only `s_tile = sims[r0:r1].astype(np.float64)` (`8192 × 32 × 8 = 2.0 MiB`, L2-cache resident!).
  - Compute `adj_tile = np.maximum(0.0, s_tile - base) / np.maximum(1e-6, 1.0 - base)` (when `kind == "dense" and n >= 8`, else `s_tile`).
  - Run the exact log-sum-exp (`tau = 0.06`) and asymmetric negative attenuation equations on `[r0:r1]`.
- Because every row `i` is independent given `base`, the output arrays `positive` and `penalty` are **0.0-ULP identical** to full-array `float64` evaluation while cutting transient per-request heap allocations at `N = 1,000,000` from `> 600 MiB` to **`2 MiB`**.

---

### 2.5 Vectorized CSC Sparse Scoring in `src/tiny_rec/retrieval.py`

For `SparseIndex`:
- Given a batch of sparse query dicts `[q_0, ..., q_{B-1}]`:
  - Allocate `part_acc = np.zeros(index.part_to_pos.shape[0], dtype=np.float64)` (reused and zeroed per query in batch, or vectorized across non-empty query terms):
  - For each query `(q_dict, _)`:
    - Convert `q_terms = np.fromiter(q_dict.keys(), dtype=np.int64, count=len(q_dict))` and `q_weights = np.fromiter(q_dict.values(), dtype=np.float64, count=len(q_dict))`.
    - Locate matching terms in `index.unique_terms` via `locs = np.searchsorted(index.unique_terms, q_terms)`.
    - Filter `hit = (locs < len(index.unique_terms)) & (index.unique_terms[np.minimum(locs, len(index.unique_terms) - 1)] == q_terms)` (handle `len(unique_terms) == 0` early).
    - For each matched `(loc, qw)`:
      - `p0, p1 = index.post_indptr[loc], index.post_indptr[loc + 1]`
      - `part_acc_touched`: accumulate `np.add.at(part_acc, index.post_part_id[p0:p1], qw * index.post_values[p0:p1])` (or if many terms, slice & `np.bincount(p_ids, weights=..., minlength=P)`!).
    - Reduce parts to doc positions: `doc_scores = np.maximum.reduceat(part_acc, index.part_indptr[:-1])` (note: every doc in `SparseIndex` has `>= 1` nonzero part because empty sparse parts are rejected by `vectors.parse`!).
    - Slice `elig_pos` (`doc_scores[elig_pos]`) into `sims[:, col]`, then zero only touched `part_acc` entries (or `part_acc.fill(0.0)`).

---

### 2.6 Tie-Break-Exact `O(N)` `shortlist()` & Vectorized Adjustments in `src/tiny_rec/ranking.py`

1. **Vectorize `context_matches` & `seen` Recency Penalty (`ranking._pool`, lines 87–95)**:
   - When `documents` is a `CatalogDocSequence` (or `Catalog` view):
     - **`context_matches`**: Instead of `[_context_score(d["metadata"], context, matches) for d in documents]`, iterate over the `<= 10` rules in `matches.items()`:
       - `label = context.get(key)`
       - If `isinstance(label, str)`: look up matching segment rows in `segment.tag_postings.get((rule["document_field"], label))` (intersected with `eligible` via `np.searchsorted(elig_rows, tag_rows)`!) and add `adjust[matched_elig_indices] += rule["boost"]` in `O(|matches| log N)`!
     - **`selection.seen` recency penalty (`-0.35`)**: Instead of looping `for i, d in enumerate(documents):` over `N = 250,000` docs when the user has only `30` seen items, compare `len(selection.seen)` vs `len(documents)`:
       - Iterate over `doc_id, (_, last_ts)` in `selection.seen.items()`: if `selection.now - last_ts <= options.recent_seconds`, resolve `doc_id` to its eligible index `i` (via `elig_id_to_idx` or `segment.id_to_row` + `searchsorted`) and subtract `0.35` from `adjust[i]`! (`O(|seen| log N)` — `0.02 ms` vs `25 ms`!).
2. **Tie-Break-Exact `O(N)` `shortlist(order, scores)`**:
   - Let `m = len(order)`. If `m <= max(256, budget * 4)` or `control`: keep the existing compact sort (fast on `<= 256` items).
   - For `m > max(256, budget * 4)` (`not control`):
     - Build `known_doc_mask: np.ndarray` (`bool`, shape `(len(documents),)`), setting `True` at eligible indices of `selection.seeds | selection.interacted | selection.seen.keys()` in `O(|known| log N)`.
     - Use this exact tie-preserving top-$K$ helper on any subarray `sub_order` (already in tie-break permutation order!) with scores `s_sub = scores[sub_order]`:
       ```python
       def _top_k_stable(sub_order: np.ndarray, s_sub: np.ndarray, k: int) -> np.ndarray:
           if len(sub_order) <= k:
               return sub_order[np.lexsort((np.arange(len(sub_order)), -s_sub))]
           if k <= 0:
               return sub_order[:0]
           # Find exact k-th largest score threshold in O(m) C introselect:
           thresh = float(-np.partition(-s_sub, k - 1)[k - 1])
           above = np.flatnonzero(s_sub > thresh)
           need = k - len(above)
           # Because sub_order is already in tie-break order, the first `need` tied positions
           # are guaranteed to be the exact stable tie-break winners!
           tied = np.flatnonzero(s_sub == thresh)[:need]
           picked = np.concatenate((above, tied)) if len(above) else tied
           return sub_order[picked[np.lexsort((picked, -s_sub[picked]))]]
       ```
     - When `options.prefer_unseen and known_doc_mask.any()`:
       - Split `unk = order[~known_doc_mask[order]]` and `kn = order[known_doc_mask[order]]`.
       - The top-$K$ of the full preference order is `_top_k_stable(unk, scores[unk], K)` (appending `_top_k_stable(kn, scores[kn], K - len(unk))` only if `len(unk) < K`).
     - Vectorize `interest_reps` (`len(selection.interests) > 1`) and `novel` (`discovery_count(limit) > 0`) when `documents` is backed by a single dense space (or all-dense spaces):
       - Multiply eligible centers (`<f2` tiled to `<f4 * center_inv_norms`) against stacked interest vectors `(D, |I|)` in `8,192`-row tiles (`~2 ms` at `250k`) to obtain `best_sim` (`float32`, length `N_elig`) and per-interest boolean match masks (`cluster == g` or `sim >= options.interest_similarity`).
       - For each interest `g`, pick the single best index under `(known_doc_mask[i], -scores[i], perm_rank[i])` in `O(N)` without sorting (falling back to best `sim > 0` under the same tie-break key when no doc hits `>= interest_similarity`, matching lines 137–145 of `ranking.py` identically!).
       - For `novel`, filter `unk` by `novel_mask` (`best_sim_defined & ~any_interest_matched`) and call `_top_k_stable(..., K_disc)`.
       - For `leaders` (`options.diverse`), inspect `reserved` + `_top_k_stable` window (`min(m, max(budget * 4, limit * 16))`); if fewer than `limit` distinct clusters appear in that window, find each cluster's best `(known, -score, perm_rank)` winner in `O(m)` vectorized NumPy (`np.minimum.at`) and take the top `limit` distinct clusters.
       - Merge `dedup([*reserved, *top_budget_from_order])[:budget]` in `O(budget)`.

---

## 3. Phase 3 Tests & Quantitative Acceptance Gates

Create `tests/test_phase3_vectorized_retrieval.py` verifying:
1. **0.0-ULP Quantile & Pooling Equivalence**:
   - Test `_cone_baseline_30(sims)` against `np.minimum(0.78, np.quantile(sims, 0.30, axis=0))` on `N = 25_000, B = 16` across uniform, anisotropic cone, all-zero (`0.0`), high-cone (`> 0.85`), and heavily tied arrays: assert **exact bit-for-bit equality (`np.array_equal` / `atol=1e-15`)**.
2. **100% Tie-Break-Exact `shortlist()` Differential Fuzz Test**:
   - Run 50 randomized trials at `N = 2_000` (above the `256` fast-path threshold) covering:
     - All-zero cold scores (`scores == 0` for all `2,000` items — maximum tie stress!), quantized/discrete duplicate scores, negative scores, `prefer_unseen=True/False`, `diverse=True/False`, single & multi-interest profiles (`interest_reps` with and without `>= 0.80` matches), `exploration=0.0/0.2/0.5`, `seen`/`interacted`/`seeds` overlaps, and `context_matches`.
   - Compare the new vectorized `shortlist()` against the original reference Python `shortlist()` implementation: assert **`new_shortlist == ref_shortlist` (100% identical index list in identical order on all 50 trials)** and identical post-`_pool` `rng` state!
3. **Zero-Copy Hidden-Item & `allowlist` Benchmark (`50,000` 384-d Docs)**:
   - Measure `recommend` with `16` references + `1` hidden item at `50,000` docs: assert median engine `before_decision_write` latency is **`< 25.0 ms`** (target `~8–14 ms`, vs `137.9 ms` pre-plan).
4. **Run Full Mandatory Verification Gate** from [`README.md`](./README.md).
