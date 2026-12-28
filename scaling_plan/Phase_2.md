# Phase 2: Rollback-Safe Base + Delta Incremental `Catalog` Updates

## 1. Objective & Scope

Eliminate the **`O(N)` full-catalog SQLite reload freeze** on document writes (`1.22 s` at `100k` docs, `5.82 s` at `250k` docs, `~20+ s` at `1M` docs) while maintaining **100% SQLite transaction rollback safety** across multi-threaded HTTP requests and caller-managed embedded transactions.

After Phase 2:
- Single-document `PUT /v1/documents/{id}` and `DELETE /v1/documents/{id}?revision=N` cause the next `/v1/recommend` to apply an incremental delta in **`< 1.5 ms`** regardless of whether the base catalog holds `10^4` or `10^6` documents.
- Rolled-back write transactions **never** pollute in-memory `Engine.cache` state.
- Bounded delta segments automatically compact back into a single contiguous `CatalogSegment` once unique delta changes exceed `max(512, int(0.02 * base.n))`.

### Files to Modify / Create
- **Modify**: `src/tiny_rec/store.py`, `src/tiny_rec/vectors.py`, `src/tiny_rec/engine.py`, `src/tiny_rec/retrieval.py`
- **Create**: `tests/test_phase2_incremental_catalog.py`

---

## 2. Why Direct In-Memory Mutation on `PUT`/`DELETE` Is Unsafe

Do **not** mutate `Engine.cache[app]` inside `Engine.document()`!
1. In embedded Python usage (`with db: core.document(db, ...); raise RuntimeError`) or multi-part validation errors (`tests/test_hybrid.py::test_invalid_part_rolls_back_everything`), the caller's SQLite transaction can **roll back** after `Engine.document()` returns or fails partway through a transaction.
2. In multi-connection usage (or separate CLI processes running `claim-legacy` or batch ingestion against the same SQLite WAL file), `Engine` only learns of committed writes by reading SQLite inside `Engine.catalog(db, app)`.

**Solution**: Record committed `(app, generation, document_id)` transitions inside a lightweight SQLite ring-buffer table `catalog_changes` **in the exact same transaction** as `documents` and `catalogs`. If a transaction rolls back, SQLite rolls back `catalog_changes` and `catalogs.generation` atomically.

---

## 3. Exact Schema & Write-Path Changes

### 3.1 `src/tiny_rec/store.py`
In `store.initialize(path)`, add `catalog_changes` inside `db.executescript(...)`:

```sql
CREATE TABLE IF NOT EXISTS catalog_changes (
  app TEXT NOT NULL,
  generation INTEGER NOT NULL,
  id TEXT NOT NULL,
  PRIMARY KEY(app, generation)
);
```

### 3.2 `src/tiny_rec/engine.py` (`Engine.document`)
When a document write or tombstone is **not** a no-op idempotent replay (`not same_revision(old, revision, fingerprint)`), update `catalogs` and `catalog_changes` atomically:

```python
MAX_CHANGELOG = 4096

row = db.execute(
    """INSERT INTO catalogs VALUES (?, 1)
       ON CONFLICT(app) DO UPDATE SET generation = generation + 1
       RETURNING generation""",
    (app,),
).fetchone()
new_gen = int(row[0])
db.execute(
    "INSERT OR REPLACE INTO catalog_changes VALUES (?, ?, ?)",
    (app, new_gen, doc),
)
if new_gen % 256 == 0:
    db.execute(
        "DELETE FROM catalog_changes WHERE app=? AND generation<=?",
        (app, new_gen - MAX_CHANGELOG),
    )
```
*(SQLite 3.35+ supports `RETURNING generation`; Python 3.11 bundles SQLite ≥ 3.39 on macOS/Linux/Windows. Verify `sqlite3.sqlite_version_info >= (3, 35, 0)`—it is standard in Python 3.11.)*

### 3.3 `src/tiny_rec/vectors.py` (`claim_legacy`)
In `claim_legacy(db, app, space)`:
When `updated > 0`, `claim_legacy` rewrites `vector_layout` across all legacy rows in `app` while bumping `generation` by `1`. Clear `catalog_changes` for `app` in that transaction:
```python
db.execute("DELETE FROM catalog_changes WHERE app=?", (app,))
```
When `Engine.catalog(db, app)` sees fewer rows in `catalog_changes` than `db_gen - cached.generation`, it detects the discontinuity and cleanly performs a full streaming load!

---

## 4. Two-Tier `Catalog` (`Base + Delta`) Design

### 4.1 Data Structure in `src/tiny_rec/engine.py`

Represent `Catalog` over:
- `base: CatalogSegment` — large immutable sorted segment (`N_base` rows).
- `base_alive: np.ndarray` — `bool` array of shape `(N_base,)`, `writeable=False`. `base_alive[r] == False` whenever `base.ids[r]` has been updated or withdrawn (`DELETE`) in a later generation!
- `delta: CatalogSegment | None` — tiny immutable sorted segment (`0 <= N_delta <= max(512, 0.02 * N_base)`) containing **only** the live (non-tombstoned) documents added or updated since `base` was built!
- **Disjointness Invariant**: Every live document ID in `app` is live in **either** `(base` with `base_alive[r] == True)` **or** `delta`, **never both**! Withdrawn tombstones (`body IS NULL`) are absent from `delta` and have `base_alive[r] == False` if they previously existed in `base`.

### 4.2 Incremental Update Algorithm in `Engine.catalog(db, app)`

```python
DELTA_FLOOR = 512
DELTA_RATIO = 0.02
MAX_CHANGELOG = 4096
```

Inside `with self.lock:`:
1. Fetch `generation` (`SELECT generation FROM catalogs WHERE app=?`). If `cached and cached.generation == generation: return cached`.
2. Check if incremental delta update is eligible:
   - `cached is not None`
   - `0 < generation - cached.generation <= MAX_CHANGELOG`
   - Query `rows = db.execute("SELECT generation, id FROM catalog_changes WHERE app=? AND generation>? AND generation<=? ORDER BY generation", (app, cached.generation, generation)).fetchall()`
   - Verify **exact contiguous coverage**: `len(rows) == generation - cached.generation` and `rows[0][0] == cached.generation + 1` and `rows[-1][0] == generation`. (If not—e.g. after `claim_legacy` or >4,096 writes—fall back to Phase 1's full streaming `1.0×` reload.)
3. Compute the merged delta ID set:
   - `newly_changed = {r[1] for r in rows}`
   - `prev_delta_ids = set(cached.delta.ids) if cached.delta is not None else set()`
   - `carry_over_ids = prev_delta_ids - newly_changed`
   - Total non-base touched IDs: `candidate_delta_count = len(newly_changed) + len(carry_over_ids)`.
   - Also capture all previously masked base IDs (`~cached.base_alive`) so tombstones on `base` stay masked!
   - **Compaction trigger**: If `candidate_delta_count > max(DELTA_FLOOR, int(DELTA_RATIO * max(1, cached.base.n)))` (or `cached.base.n == 0` and `candidate_delta_count > DELTA_FLOOR`):
     - Execute full streaming `1.0×` compaction reload (dropping `cached` first as in Phase 1) to produce a fresh `Catalog(base=full_seg, base_alive=np.ones(full_seg.n, dtype=bool), delta=None, ...)`.
4. **Fast Incremental Path (`< 1.5 ms`)**:
   - Copy `new_base_alive = cached.base_alive.copy()` (`100 KB` at `100k` docs, `1 MB` at `1M` docs).
   - For every `doc_id` in `newly_changed`:
     - `b_row = cached.base.id_to_row.get(doc_id)`
     - If `b_row is not None`: `new_base_alive[b_row] = False`
   - `new_base_alive.flags.writeable = False`
   - Fetch ONLY `newly_changed` from SQLite (chunked by 500 IDs if `len(newly_changed) > 500` to stay well inside SQLite's 999/32766 bind parameter limit):
     ```sql
     SELECT d.id, d.revision, d.body, d.length, d.vector_layout, d.vectors, p.created AS published
     FROM documents d LEFT JOIN published p USING(app, id)
     WHERE d.app=? AND d.body IS NOT NULL AND d.id IN (?, ...)
     ```
   - Merge the live fetched rows from `newly_changed` with the surviving slices of `cached.delta` for `carry_over_ids` (reusing `cached.delta`'s already-quantized `<f2` rows and metadata blobs for `carry_over_ids` without even re-querying SQLite for `carry_over_ids`!) in sorted `id` order to build `new_delta: CatalogSegment | None` (`None` if 0 live delta docs remain, e.g. when only tombstones occurred!).
   - Union `spaces = {**cached.base.spaces, **(new_delta.spaces if new_delta else {})}`.

### 4.3 Seamless Merged Views & Index Access Across `(base, base_alive, delta)`

To keep `snapshot.docs`, `snapshot.public_docs`, `snapshot.public`, and `snapshot.indexes` completely transparent to callers:
1. **O(1) Document Lookup (`Catalog.lookup(doc_id) -> tuple[CatalogSegment, int] | None`)**:
   - Check `delta` first: if `delta is not None and (r := delta.id_to_row.get(doc_id)) is not None: return (delta, r)`.
   - Check `base`: if `(r := base.id_to_row.get(doc_id)) is not None and base_alive[r]: return (base, r)`.
   - Else `None`.
2. **Deterministic Sorted Iteration (`document_id` Ascending Order)**:
   - Remember: Tiny Rec requires eligible documents to be ordered in **deterministic ascending `document_id` order** (`engine.py:404`: `# Catalog iteration is already in stable document ID order`).
   - Since `base.ids` (filtered by `base_alive`) and `delta.ids` are **both strictly sorted**, merging them into a virtual or indexed view `(seg_flag, row_idx)` uses a single `np.searchsorted(base_live_ids, delta.ids)` merge (`O(N_delta log N_base)` — for `N_delta <= 512`, `512 * 18` string comparisons takes **`< 0.15 ms`**!).
   - Precompute on `Catalog` creation (`< 0.3 ms` when `delta` is non-empty, `0.0 ms` when `delta is None` and `base_alive.all()`):
     - When `delta is None and base_alive.all()` (the common steady state after load/compaction): `Catalog` wraps `base` directly with zero indirection!
     - When `delta is not None` or `not base_alive.all()`: precompute compact merged index arrays for `public` (`public_seg_ids` / `public_rows` or merged order table) and expose `CompositeSpaceIndex(base_idx, base_alive, delta_idx, merge_map)` (or `CatalogView`) so `retrieval.score` tiles `base` (masked by `base_alive & eligible`) + `delta` (`<= 512` rows) and places results in exact sorted `document_id` order with **zero copy of `base` matrices**!

---

## 5. Phase 2 Tests & Quantitative Acceptance Gates

Create `tests/test_phase2_incremental_catalog.py` verifying:
1. **Bit-Exact Equivalence Between Incremental Delta State and Fresh Cold Reload**:
   - Build a `2,000`-doc 3-space hybrid catalog (`dense + sparse + multivector`).
   - Perform a mixed sequence of operations across multiple transactions:
     - Insert `50` new documents (`IDs` sorting before, in the middle of, and after existing `base` IDs).
     - Update `50` existing documents at `revision=2` (changing visibility `public ↔ restricted`, metadata cluster tags, and vectors).
     - `DELETE` (tombstone) `30` existing `base` documents and `10` newly added `delta` documents at `revision=3`, plus a pre-arrival tombstone at `revision=1` followed by `PUT` at `revision=2`.
   - Instantiate a second fresh `Engine()` (`fresh_core`) against the exact same SQLite file (forcing a cold single-segment load) and run `20` `recommend` requests (`public`, `allowlist`, `seed_document_ids`, `seed_vectors`, `context_matches`, `hide` states) on both `incremental_core` and `fresh_core`.
   - Assert **100% identical responses and decision `audit` records** (excluding `timing_ms` and random `decision_id` / `impression_token` strings).
2. **SQLite Transaction Rollback Safety**:
   - Load catalog at `generation = 1`. Start a manual transaction (`db.execute("BEGIN IMMEDIATE")`), write 3 documents via `core.document(...)`, then execute `db.rollback()`.
   - Assert `core.catalog(db, "app").generation == 1` and none of the rolled-back documents exist in `snapshot.docs` or `recommend` results.
3. **Automatic Threshold Compaction**:
   - Insert `600` new documents one-by-one past `DELTA_FLOOR = 512`; verify `snapshot.delta is None` and `snapshot.base_alive.all()` once compaction triggers, and results remain identical.
4. **1-Document Update Latency Benchmark (`50,000` 384-d Docs)**:
   - Load `50,000` 384-d docs (`~380 ms` initial load). Issue `1` `core.document(...)` update at `revision=2` and measure `core.catalog(db, "app")` refresh time: assert refresh completes in **`< 15.0 ms`** (target `< 2 ms` on Apple Silicon, vs `473 ms` full reload previously — `>30×` faster).
5. **Run Full Mandatory Verification Gate** from [`README.md`](./README.md).
