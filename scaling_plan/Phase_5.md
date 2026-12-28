# Phase 5: Two-Phase Read-Snapshot Scoring, Optimistic `< 0.5 ms` Write Commits & Thread-Local VW Workspaces

## 1. Objective & Scope

Unlock **multi-core horizontal thread scaling** on single-node deployments by removing CPU-bound retrieval, clustering, shortlisting, and Vowpal Wabbit inference from both SQLite's single-writer `BEGIN IMMEDIATE` transaction lock and Python's global `_workspace_lock`.

Currently in `src/tiny_rec/api.py`, `POST /v1/recommend` wraps the entire `core.recommend(...)` call inside `BEGIN IMMEDIATE` (`api.py:148-150`). Because SQLite `WAL` permits only one active write transaction at a time, holding `BEGIN IMMEDIATE` during `15–50 ms` of vector math caps node throughput to `20–65 req/s` even on a 16-core server.

After Phase 5:
- **Phase A (Read Snapshot)**: Reads consistent state inside a non-blocking SQLite `WAL` read transaction (`BEGIN`), immediately closes the read snapshot, and executes all NumPy BLAS + shortlist + VW scoring concurrently across all worker threads (NumPy BLAS and native C++ VW release the GIL!).
- **Phase B (`< 0.5 ms` Optimistic Commit)**: Acquires `BEGIN IMMEDIATE` only to verify 5 indexed watermarks (`request_id`, `catalogs.generation`, `policies.revision`, actor `profiles.revision` + `events` count, and active model/trial state) and batch-insert `impressions` + `decisions` (falling back to a single-transaction retry inside `BEGIN IMMEDIATE` on the rare microsecond race where a watermark changed mid-flight—guaranteeing **strict serializability**).
- **Thread-Local VW Serving Pool**: Replaces the global `ranking._workspace_lock` with a `threading.local()` bounded LRU of `vowpalwabbit.Workspace` instances with deterministic `atexit` cleanup.

### Files to Modify / Create
- **Modify**: `src/tiny_rec/rollout.py`, `src/tiny_rec/ranking.py`, `src/tiny_rec/engine.py`, `src/tiny_rec/api.py`
- **Create**: `tests/test_phase5_concurrency.py`

---

## 2. Critical Hazard Avoided: Preventing Read-to-Write Lock Upgrades in `rollout.py`

In `src/tiny_rec/rollout.py` (`choose()`, lines 131–187), two database **writes** can happen mid-recommendation:
1. Line 144: `freeze(db, scope, "incumbent_changed")` (`UPDATE adaptive_state ...; UPDATE adaptive_trials ...`).
2. Line 162: `db.execute("INSERT INTO adaptive_actors VALUES (?,?,?,?,?,?,?)", ...)` when enrolling a new actor into a running 14-day adaptive trial.

> [!CAUTION]
> **Never execute `INSERT` or `UPDATE` inside a deferred `BEGIN` read transaction in SQLite!** Upgrading a deferred read transaction to a write transaction fails immediately with `SQLITE_BUSY` (ignoring `busy_timeout`!) whenever another writer holds the WAL lock.

### Exact Refactor in `src/tiny_rec/rollout.py`
Split `rollout.choose(db, scope, actor, now, strategy, info)` into:
1. **`rollout.plan_choice(db, scope, actor, now, strategy, info) -> tuple[sqlite3.Row | None, list[tuple]]`**:
   - Purely **read-only** (`SELECT` only).
   - Returns `(active_model_row, pending_ops)` where `pending_ops` is `[]`, `[("freeze", "incumbent_changed")]` (when incumbent changed, in which case `plan_choice` treats the trial as cancelled and uses `version = _active(db, scope)` without mutating DB yet), or `[("enroll", (*key, now, int(arm_val)))]`.
2. **`rollout.apply_choice(db, scope, pending_ops) -> bool`**:
   - Called inside `BEGIN IMMEDIATE`.
   - For `("freeze", reason)`: calls `freeze(db, scope, reason)`.
   - For `("enroll", (app, surf, rev, ver, actor, enrolled_ts, treat_int))`:
     - Re-checks `running(db, scope)` still matches `ver` and `parent`/`logistic` are unchanged (if not, returns `False` to trigger the clean `BEGIN IMMEDIATE` fallback!).
     - Executes `INSERT OR IGNORE INTO adaptive_actors VALUES (?,?,?,?,?,?,?)` (note: if another concurrent request for the same `actor` enrolled them `2 ms` earlier, their earlier `enrolled <= enrolled_ts <= now` and deterministic `treatment == treat_int` are preserved, satisfying `trial.py:86`'s `start <= created <= start + horizon` invariant!).
   - Returns `True` if applied cleanly, `False` if trial state changed mid-flight.
3. Keep **`rollout.choose(db, scope, actor, now, strategy, info)`** as a 3-line wrapper calling `active, ops = plan_choice(...); apply_choice(db, scope, ops); return active` so all existing callers and single-transaction embedded `Engine.recommend(db, ...)` preserve their exact API.

Similarly, in `src/tiny_rec/feed.py`:
- Split `feed.inventory(...)` so that in read-only snapshot mode (`readonly=True`), a cache/DB miss computes `(key, groups, pending_payload_bytes)` in memory **without** executing `INSERT INTO feed_inventories` yet, deferring `INSERT OR IGNORE INTO feed_inventories VALUES (?,?,?)` to Phase B (`BEGIN IMMEDIATE`)!

---

## 3. Two-Phase HTTP Recommendation Execution (`engine.py` & `api.py`)

### 3.1 Preserving Embedded Python `Engine.recommend(db, app, body, now)`
Keep `Engine.recommend(self, db, app, body, now)` with its exact signature and single-transaction behavior for embedded callers (`with db: db.execute("BEGIN IMMEDIATE"); core.recommend(db, ...)`). Refactor shared preparation, pure-CPU drawing, and persistence helpers (`_read_recommend_state`, `_compute_recommend`, `_commit_recommend`) so zero logic is duplicated between `recommend()` and `recommend_concurrent()`.

### 3.2 `Engine.recommend_concurrent(self, connect_fn, app, body, now)`

#### Phase A1: Short Non-Blocking Read Snapshot (`< 0.5 ms`)
Open `db = connect_fn()`:
1. Start a read snapshot (`db.execute("BEGIN")`).
2. Read and record the **5 consistency watermarks** alongside the request inputs:
   - `policy = get_policy(db, app, surface)` → watermark `w_policy_rev = policy["revision"]`
   - `prev = db.execute("SELECT * FROM decisions WHERE app=? AND request_id=?", (app, body["request_id"])).fetchone()`
   - `rev = profile_revision(db, app, actor)` → watermark `w_profile_rev = rev`
     - Verify `rev >= body.get("min_profile_revision", 0)` (else close & raise `503 profile_watermark_unavailable` immediately with **zero write lock acquired**!).
   - `snapshot = self.catalog(db, app)` → watermark `w_cat_gen = snapshot.generation`
   - `weights, hidden = profile(db, app, actor, surface, policy, now)`
   - **Fast Read-Only Idempotency Replay / Conflict Exit**:
     - If `prev is not None`:
       - Verify `prev["fingerprint"] == fp` (else raise `409 idempotency_conflict`), check `now < prev["created"] + DECISION_TTL` and item eligibility/revisions (returning cached `old` response or raising `409 decision_superseded`) — **closing the read snapshot without ever touching `BEGIN IMMEDIATE`!**
   - Read compressed positive timestamps (`_compress_positives` query if `len(pos_sources) > 6`), `feed.inventory(..., readonly=True)` (`pending_inventories` list of `(inv_key, app, blob)`), `feed.prepare(...)` (also capturing watermark `w_actor_events = total effective event rows read for (app, actor)` and `w_first_feed = info["first_feed"]`), `popular` counts if `control == "popular"`, `active, rollout_ops = rollout.plan_choice(...)`, `w_vw_active = bandit._active(db, scope_key)`, `w_log_active = learning.active_version(db, *scope_key)`, and `w_adaptive_frozen` (`SELECT frozen FROM adaptive_state WHERE ...`).
3. **End the read transaction immediately** (`db.commit()`) before CPU scoring so no WAL read mark is held during scoring!

#### Phase A2: Lock-Free Parallel CPU Scoring
With **no SQLite transaction open**:
1. Execute `draw(active)` (`ranking.rank(...)` — tiled BLAS `SGEMM`, `shortlist()`, slot mask sampling, VW inference; if VW raises a scoring exception when `active` or `w_adaptive_state_exists`, re-run `draw(None)` and flag `needs_recover = True`).
2. If `strategy == "dense" and policy.get("objective") and w_adaptive_frozen == 0` (and not `needs_recover`): run `routing.shadow(audit, snapshot.docs, all_refs, snapshot.indexes, seed)`.
3. Mint `impression_token`s (`secrets.token_urlsafe(24)`), build `imp_rows` list, build `response`, record `audit["timing_ms"]`, and pre-serialize `packed_response = packed(response)` and `packed_audit = packed(audit)` **outside** the write lock!

#### Phase B: Sub-Millisecond `BEGIN IMMEDIATE` Commit (`< 0.4 ms`)
On the same connection `db`:
1. Acquire `db.execute("BEGIN IMMEDIATE")`.
2. **Verify Watermarks** (all indexed PK / prefix lookups):
   - **Check 1 (`request_id` race)**: `race_prev = db.execute("SELECT * FROM decisions WHERE app=? AND request_id=?", (app, body["request_id"])).fetchone()`. If `race_prev is not None` (a duplicate concurrent retry committed while we scored!): run the standard idempotency replay / `409` check against current state and return!
   - **Check 2 (Catalog / Policy / Actor / Model Watermarks)**:
     - Current `catalogs.generation` == `w_cat_gen`
     - Latest `policies.revision` for `(app, surface)` == `w_policy_rev`
     - `profile_revision(db, app, actor)` == `w_profile_rev`
     - Current effective event count for `(app, actor)` (`SELECT COUNT(*) FROM events WHERE app=? AND actor=? AND effective=1 AND received<=? AND occurred<=?`) == `w_actor_events`
     - If `w_first_feed` was `True`: `(SELECT 1 FROM decisions WHERE app=? AND actor=? AND surface=? LIMIT 1) is None`
     - `bandit._active(db, scope_key) == w_vw_active` and `learning.active_version(db, *scope_key) == w_log_active` and current `adaptive_state.frozen == w_adaptive_frozen`
   - **Fallback on Any Mismatch**: If any check fails (or `rollout.apply_choice(db, scope_key, rollout_ops)` returns `False`), fall back immediately to `return self.recommend(db, app, body, now)` inside the already-held `BEGIN IMMEDIATE` transaction!
3. **Batch Commit**:
   - If `pending_inventories`: `db.executemany("INSERT OR IGNORE INTO feed_inventories VALUES (?,?,?)", pending_inventories)`
   - If `needs_recover`: `rollout.recover(db, scope_key, info)`
   - If `imp_rows`: `db.executemany("INSERT INTO impressions VALUES (?,?,?,?,?,?,?,?,?)", imp_rows)`
   - `db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)", (...))`
4. `COMMIT` and close `db`.

### 3.3 Wiring `src/tiny_rec/api.py`
In `api.py`:
- Keep `tx(fn, *args)` (`BEGIN IMMEDIATE`) for `PUT /v1/documents/{id}`, `DELETE /v1/documents/{id}`, `PUT /v1/surfaces/{surface}/policy`, and `POST /v1/events`.
- For `POST /v1/recommend`, translate `sqlite3.OperationalError` (`locked`/`busy`) to `503 unavailable` around `core.recommend_concurrent(lambda: connect(db_path), auth["app"], b, now())` inside `run_in_threadpool`!

---

## 4. Thread-Local VW Workspace Pool in `src/tiny_rec/ranking.py`

Currently:
```python
_workspace_lock = threading.RLock()

@lru_cache(maxsize=4)
def _serving_workspace(model: bytes): ...
```
Because `vowpalwabbit.Workspace` C++ instances mutate internal parser/example buffers during `.predict()`, sharing one `Workspace` across threads required holding `_workspace_lock`, serializing all threads when a VW model is active!

### Replacement Design
1. Use a `threading.local()` OrderedDict LRU (`maxsize = 2` models per worker thread; a `-b 16` or `-b 20` VW model is `~0.3–4 MiB`):
   ```python
   _tls = threading.local()
   _all_workspaces_lock = threading.Lock()
   _all_workspaces: list = []  # track live Workspace objects for deterministic atexit cleanup

   def _get_thread_workspace(model: bytes):
       from collections import OrderedDict
       from vowpalwabbit import Workspace

       cache: OrderedDict | None = getattr(_tls, "vw_cache", None)
       if cache is None:
           cache = OrderedDict()
           _tls.vw_cache = cache
       ws = cache.get(model)
       if ws is not None:
           cache.move_to_end(model)
           return ws
       key_hash = hashlib.sha256(model).digest()
       # Load from temp file once per (thread, model):
       with tempfile.TemporaryDirectory() as folder:
           path = Path(folder, "policy.vw")
           path.write_bytes(model)
           ws = Workspace(arg_list=["--quiet", "-i", str(path)])
       with _all_workspaces_lock:
           _all_workspaces.append(ws)
       cache[model] = ws
       if len(cache) > 2:
           _, evicted = cache.popitem(last=False)
           try:
               evicted.finish()
           except Exception:
               pass
       return ws
   ```
2. Update `atexit` handler `_cleanup_workspaces()` to call `.finish()` (ignoring already-finished errors) and clear `_all_workspaces` before Python tears down the native `vowpalwabbit` C++ extension.
3. Also update `validation.incumbent()` (`src/tiny_rec/validation.py:72-86`) to use `_get_thread_workspace(model["model"])` without blocking HTTP serving threads!

---

## 5. Phase 5 Tests & Quantitative Acceptance Gates

Create `tests/test_phase5_concurrency.py` verifying:
1. **Concurrent Multi-Thread Race & Serializability Stress Test**:
   - Launch `8` concurrent threads against one SQLite `WAL` file issuing interleaved:
     - `POST /v1/recommend` (including duplicate concurrent retries of the *exact same* `request_id` and conflicting payloads on the *same* `request_id`!),
     - `POST /v1/events` (`$visible`, `save`, `dislike` with `hide`, `undo`),
     - `PUT /v1/documents/{id}` updates, and
     - Running 14-day `adaptive_trials` enrolling new actors concurrently!
   - Assert:
     - Zero `500` errors, zero `sqlite3.OperationalError: cannot start a transaction within a transaction` / lock-upgrade errors, and `PRAGMA integrity_check == "ok"`.
     - Concurrent identical `request_id` retries return the **exact same** `decision_id` and `impression_token`s (`SELECT COUNT(*) FROM decisions WHERE request_id=?` is `1` and `impressions` has no duplicate rows!).
     - Concurrent conflicting `request_id` payloads return `200` for the winner and `409 idempotency_conflict` for the conflict.
     - Every actor enrolled in `adaptive_trials` passes `trial.assess(...)` consistency checks (`inconsistent` is not triggered!).
2. **Thread-Local VW Serving Determinism**:
   - Promote both a `ccb` VW model and a `signals` VW model; run `40` requests concurrently across `6` threads and compare every returned slate and `audit` against single-threaded `Engine.recommend`: assert **100% identical items, propensities, and `objective_probability` scores**.
3. **Parallel Throughput Scaling Check**:
   - Verify multi-threaded recommendation throughput (`workers=4` on a `50,000`-doc catalog) exceeds single-worker throughput without lock failures.
4. **Run Full Mandatory Verification Gate** from [`README.md`](./README.md).
