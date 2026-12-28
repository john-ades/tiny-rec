# Phase 4: Base + Delta `feed_inventories`, Streaming `prune` & Blocked `SGEMM` Exact Leader Clustering

## 1. Objective & Scope

Eliminate the remaining two catalog-wide scaling cliffs in `feed.py` and `maintenance.py`:
1. **Per-User Hidden-Item Inventory Explosion (`1.26 MB` SQLite write per unique hidden set at `250k` docs)**: Replace full `N - |hidden|` list duplication in `feed_inventories` with **`~120-byte` Base + Delta inventory records** (`{"base": base_key, "drop": [...], "patch": [...]}`) decoded transparently by `feed.py`, `maintenance.py`, and `evals/ledger.py`, while pinning base public inventories in memory so per-user exclusions never evict the shared cluster map.
2. **Quadratic `SGEMV` Inferred Leader Clustering (`3.7 s` at `20k` untagged docs)**: Replace document-by-document `rows[:C] @ center` vector-matrix calls in `feed.clusters()` with **`B = 512` blocked `SGEMM` + intra-block Gram triangle resolution**, achieving a **`7.5×–15×` speedup** while producing **100% identical `spaces-cosine-v2` cluster labels**.
3. **Unbounded RAM in `maintenance.prune()`**: Stream audit compactions/deletions in bounded batches and track `base` dependencies of retained delta inventories so base snapshots are never orphaned.

*(Confirmed architecture constraint: No external tool outside `evals/ledger.py`, `feed.py`, and `maintenance.py` reads `feed_inventories` raw SQL directly.)*

### Files to Modify / Create
- **Modify**: `src/tiny_rec/feed.py`, `src/tiny_rec/engine.py`, `src/tiny_rec/maintenance.py`, `evals/ledger.py`
- **Create**: `tests/test_phase4_inventories_clustering.py`

---

## 2. Blocked `SGEMM` Exact Leader Clustering (`src/tiny_rec/feed.py`)

### Mathematical Proof of Exactness (`CLUSTER_VERSION = "spaces-cosine-v2"`)
In `feed.clusters(docs, options)`, documents with a valid string in `metadata[options.cluster_field]` receive `"tag:" + value`. The remaining untagged documents `missing` (in deterministic ascending `document_id` order) are clustered greedily: document $t$ joins the earliest leader $k < C_t$ maximizing cosine similarity if $\max_{k < C_t} \text{sim}(d_t, L_k) \ge \theta_{\text{sim}}$ (`options.similarity`), and otherwise becomes leader $C_t$ with label `"doc:" + d_t["id"]`.

Processing `missing` in blocks of $B = 512$ documents $V_{\text{block}} \in \mathbb{R}^{m \times D}$ ($m \le 512$):
1. All leaders discovered **prior** to this block ($L_{\text{prior}} \in \mathbb{R}^{C \times D}$) are scored for all $m$ documents in **one single BLAS `SGEMM` call**:
   $$S_{\text{prior}} = V_{\text{block}} L_{\text{prior}}^\top \in \mathbb{R}^{m \times C}$$
   yielding each row $b$'s best prior leader index `best_prior_idx[b] = argmax_k S_prior[b, k]` and score `best_prior_val[b]` (`-inf` when $C = 0$).
2. All pairwise similarities **within** the current block are computed in one tiny $m \times m$ Gram multiply:
   $$S_{\text{self}} = V_{\text{block}} V_{\text{block}}^\top \in \mathbb{R}^{m \times m}$$
3. Sequential resolution loop across $b = 0, \dots, m - 1$ (comparing at most $m \le 512$ intra-block scalar floats in registers):
   ```python
   local_leaders: list[int] = []
   local_keys: list[str] = []
   for b in range(m):
       bv = float(best_prior_val[b])
       bk = keys[int(best_prior_idx[b])] if C else None
       for lb, lk in zip(local_leaders, local_keys):
           sv = float(S_self[b, lb])
           if sv > bv:  # strict `>` preserves earliest-leader argmax tie-breaking!
               bv, bk = sv, lk
       doc_id = missing_ids[start + b]
       if bv >= thresh and bk is not None:
           labels[doc_id] = bk
       else:
           k = "doc:" + doc_id
           labels[doc_id] = k
           local_leaders.append(b)
           local_keys.append(k)
           leaders[C + len(local_leaders) - 1] = V_block[b]
   keys.extend(local_keys)
   ```

### Columnar Fast Path in `feed.clusters()`
- When `docs` is a `CatalogDocSequence` and `options.cluster_field == "cluster"`:
  - Check `codes = segment.cluster_codes[rows]`.
  - **Zero-Allocation Tagged Fast Path**: If `np.all(codes >= 0)` (every eligible document has a host `"cluster"` tag—the recommended production configuration!), build `{ids[r]: vocab[c] ...}` (or expose a columnar `ClusterMapView(segment, rows)` `Mapping[str, str]`!) in **`< 1 ms` with zero vector math**!
  - For untagged rows (`codes < 0`) in a single active dense space: extract their `<f4` normalized centers (`centers[pos].astype(np.float32) * center_inv_norms[pos, None]`) directly in `512`-row slabs and run the blocked `SGEMM` algorithm above!
- For multi-space untagged documents (`len(active_spaces) > 1` or sparse spaces): keep `_Leaders` accumulation (upgrading dense `_Leaders.accumulate` to blocked `SGEMM` when `missing` > 512).

---

## 3. Base + Delta `feed_inventories` Architecture

### 3.1 Payload Formats & Unified Decoder `feed.load_inventory(db, app, key)`

`feed_inventories.payload` remains a `zlib`-compressed UTF-8 JSON `BLOB`. `json.loads(zlib.decompress(payload))` may now be **either**:
1. **Base Inventory (`list`)** — identical to `1.0.0`:
   ```json
   [["doc-1", 1, "tag:tech", 1700000000.0], ["doc-2", 3, "doc:doc-2", 1700000050.0]]
   ```
2. **Delta Inventory (`dict`)** — derived from a committed Base Inventory in the same `app`:
   ```json
   {
     "base": "<64-char-sha256-of-base-public-inventory>",
     "drop": ["doc-0000500", "doc-0001920"],
     "patch": [["doc-0000504", 1, "doc:doc-0000504", 1700000010.0]]
   }
   ```
   - `drop`: sorted list of `document_id`s present in `base` that are excluded from this eligible set (e.g. actor's active `hidden & public` items).
   - `patch`: list of `[id, revision, cluster_group, published_ts]` overriding `base` entries (empty `[]` whenever no hidden item was an inferred `"doc:<hidden_id>"` cluster leader!).

Implement in `src/tiny_rec/feed.py`:
```python
def load_inventory(db, app: str, key: str) -> dict[str, tuple[int, str, float | None]]:
    """Reconstruct {doc_id: (revision, cluster, published)} for base or delta inventories."""
    row = db.execute(
        "SELECT payload FROM feed_inventories WHERE id=? AND app=?", (key, app)
    ).fetchone()
    if not row:
        raise ValueError("missing historical inventory")
    raw = json.loads(zlib.decompress(row[0]))
    if isinstance(raw, list):
        return {i: (rev, g, born) for i, rev, g, born in raw}
    base_map = dict(load_inventory(db, app, raw["base"]))
    for dropped_id in raw.get("drop", ()):
        base_map.pop(dropped_id, None)
    for i, rev, g, born in raw.get("patch", ()):
        base_map[i] = (rev, g, born)
    return base_map
```

### 3.2 Delta Creation Rules in `feed.inventory(...)`

Update `Engine.recommend` and `feed.inventory`:
1. **Two-Tier Inventory Cache on `Engine`**:
   - Keep up to `8` **base public** inventories in `self.base_groups` (`LRUCache / OrderedDict`, maxsize `8`) and up to `32` **subset/delta** inventories in `self.groups` (maxsize `32`), always verifying `SELECT 1 FROM feed_inventories WHERE id=?` inside the current transaction before trusting a cache hit (preserving rollback safety!).
   - This guarantees 100 concurrent users with distinct `hide` lists **never** evict the shared `base_groups` map!
2. **When `scope["mode"] == "public"` and `hidden` has `1 <= len(hidden & public) <= 0.10 * len(public)`**:
   - First ensure the **base public inventory** `(base_key, base_groups)` for `(app, generation, options, public_digest)` exists in `feed_inventories` and `self.base_groups`.
   - Compute deterministic delta key:
     ```python
     dropped = sorted(hidden_in_public)
     key = digest(["delta-v1", base_key, dropped])
     ```
   - On DB/cache miss for `key`:
     - Check if any `h` in `dropped` was an inferred leader `"doc:" + h`:
       - Build `dropped_leaders = {"doc:" + h for h in dropped}`.
       - Fast check: if all docs have `"tag:..."` clusters (or no surviving doc in `base_groups` has `base_groups[d] in dropped_leaders`), then **`patch = []`** and `groups` is simply a lightweight `DeltaGroupMap(base_groups, frozenset(dropped), {})` (`Mapping[str, str]` with **O(1) memory — zero copy of `250,000`-entry `base_groups` dict!!**)!
       - Rare fallback: if a hidden doc was an untagged inferred leader `"doc:" + h` that had followers, run `clusters(docs, options)` on the untagged subset and populate `patch = [[d_id, rev, new_g, pub] for ... if new_g != base_groups[d_id]]`.
     - Insert `zlib.compress(packed({"base": base_key, "drop": dropped, "patch": patch}).encode(), level=1)` (`~120 bytes`) into `feed_inventories`!

> [!TIP]
> **`DeltaGroupMap` (`__slots__ = ("_base", "_drop", "_patch")`)**: Returning a read-only `Mapping[str, str]` view over `base_groups` minus `dropped` plus `patch` avoids cloning a `250,000`-entry Python `dict` (`~12 MiB` RAM + `8 ms` copy) for every user with hidden items! Make sure `len(groups)`, `iter(groups)`, `groups[doc_id]`, `groups.get(...)`, and `groups.values()` (or `eligible_clusters_count`) work cleanly without scanning `250,000` strings in Python when `patch` is empty: store `cluster_counts: Counter` or `unique_clusters` on the cached base inventory so `len(set(groups.values()))` in `feed.prepare()` (`feed.py:276`) computes `eligible_clusters` in **`O(|dropped|)` instead of `O(N)`**!

### 3.3 Updating `evals/ledger.py` & `src/tiny_rec/maintenance.py`

1. **`evals/ledger.py` (lines 134–143)**:
   - Update the `@lru_cache(maxsize=8) def inventory(key):` closure inside `evaluate()` to delegate directly to `feed.load_inventory(db, scope[0], key)`! All downstream checks (`len(inv) == info["eligible_count"]`, `set(grades) == set(inv)`, `_slate(...)`, `cluster_ndcg`, `all_docs`, `all_groups`) will continue to work with 100% fidelity.
2. **`src/tiny_rec/maintenance.py` (`prune`)**:
   - **Protect Base Inventories Referenced by Retained Deltas**:
     - After collecting `kept_inventories` from all retained decisions, expand transitive base dependencies before computing `stale_inventories`:
       ```python
       for inv_id in list(kept_inventories):
           row = db.execute("SELECT payload FROM feed_inventories WHERE id=?", (inv_id,)).fetchone()
           if row:
               raw = json.loads(zlib.decompress(row[0]))
               if isinstance(raw, dict) and "base" in raw:
                   kept_inventories.add(raw["base"])
       ```
   - **Bounded-Memory Streaming Deletion & Compaction**:
     - Instead of accumulating all compressed audit `bytes` in `to_compact: list[tuple[bytes, str, str]]` across hundreds of thousands of retained decisions before executing `executemany`, flush `to_compact` and `to_delete` in batches of `500` rows (using a dedicated write cursor or chunked loops) so `tiny-rec prune --compact-audits` uses `< 20 MiB` of extra RAM regardless of ledger history length.

---

## 4. Phase 4 Tests & Quantitative Acceptance Gates

Create `tests/test_phase4_inventories_clustering.py` verifying:
1. **100% Exact `spaces-cosine-v2` Cluster Parity**:
   - Test blocked `SGEMM` `feed.clusters()` against a reference implementation of the original row-by-row loop on:
     - `2,500` untagged single-space dense docs ( spanning >1 block of `512`, including exact cosine ties, high-density clusters `>= 0.90`, singletons, and mixed tagged + untagged docs).
     - Multi-space (`dense + sparse + multivector`) untagged docs with custom `space_weights`.
   - Assert `new_clusters == ref_clusters` (**every single document gets the exact same `"tag:..."` or `"doc:..."` cluster ID**).
2. **Delta `feed_inventories` Correctness, Leader-Hide Edge Case & `evals/ledger.py` Compatibility**:
   - Create a `500`-doc catalog (half tagged with `metadata.cluster`, half untagged so some become `"doc:<id>"` leaders with followers).
   - User A hides a tagged doc; User B hides an untagged non-leader doc; User C hides an untagged **leader** doc `"doc:L"` that had 3 followers!
   - Verify:
     - Stored `feed_inventories` rows for Users A, B, C are compact delta dicts (`< 1 KB` each).
     - `feed.load_inventory(...)` matches a freshly computed `clusters(eligible_docs, options)` map **100% identically** for all three users (including User C's re-clustered followers!).
     - Running `evals.ledger.evaluate(db, ...)` over all decisions passes every consistency assertion (`len(inv) == eligible_count`, `cluster_ndcg`, catalog coverage).
3. **`maintenance.prune()` Base-Inventory Protection**:
   - Create a base public decision at `t = 1,000` (expired) and a User-A 1-hidden-item delta decision at `t = 995,000` (retained, referencing the `t = 1,000` base inventory!).
   - Run `maintenance.prune(..., now=1_000_000, retention_seconds=5 * 86400)`:
     - Verify the expired `t = 1,000` decision is deleted, **while the shared `base` inventory row in `feed_inventories` is preserved** because User A's retained delta inventory still references it!
     - Verify `evals.ledger.evaluate` and `tiny-rec inspect` succeed on User A's retained decision after pruning.
4. **Run Full Mandatory Verification Gate** from [`README.md`](./README.md).
