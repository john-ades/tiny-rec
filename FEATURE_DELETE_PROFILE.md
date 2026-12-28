# Feature Specification: Actor Profile Deletion (`DELETE /v1/profiles`)

## 1. Objective & Scope

Add atomic, zero-trace **Actor Profile Deletion** across Tiny Rec's HTTP `/v1` API, embedded in-process Python API, and operator CLI to support user account deletion, GDPR Art. 17 / CCPA Right-to-Erasure compliance, and full user recommendation resets—**without** adding runtime dependencies, degrading `/v1/recommend` write throughput, breaking 14-day randomized canary trials, or violating optimistic WAL snapshot serializability.

Because Tiny Rec isolates all per-request user history inside ephemeral [`feed.Selection`](src/tiny_rec/feed.py) objects with **zero in-memory per-actor caches** on [`Engine`](src/tiny_rec/engine.py), erasing an actor's rows inside a single SQLite `BEGIN IMMEDIATE` transaction takes effect immediately across all concurrent worker threads.

### Summary of Deliverables

| File | Action | Responsibility |
| --- | --- | --- |
| [`src/tiny_rec/store.py`](src/tiny_rec/store.py) | Modify | Add idempotent `erasures (app TEXT PRIMARY KEY, generation INTEGER NOT NULL)` watermark table to `initialize()`. |
| [`src/tiny_rec/engine.py`](src/tiny_rec/engine.py) | Modify | Implement `validate_actor()`, `_delete_actor()`, `delete_profile()`, `Engine.delete_profile()`, and include `erasures` generation in `_watermarks()`. |
| [`src/tiny_rec/adaptive.py`](src/tiny_rec/adaptive.py) | Modify | Guard `adaptive.step()` and `_start()` against mid-fit profile deletions so background VW jobs never commit stale models or resurrect deleted actors into `personal_readers`. |
| [`src/tiny_rec/maintenance.py`](src/tiny_rec/maintenance.py) | Modify | Implement `maintenance.delete_profile(path, *, app, actor, vacuum=False, dry_run=False)` with per-table row counts and optional WAL checkpoint + `VACUUM`. |
| [`src/tiny_rec/openapi.yaml`](src/tiny_rec/openapi.yaml) | Modify | Add `DELETE /v1/profiles?kind={kind}&id={id}` operation and `ProfileDeleteResponse` schema (`{"deleted": boolean}`). |
| [`src/tiny_rec/api.py`](src/tiny_rec/api.py) | Modify | Add `"profiles"` to `VALID_SCOPES` and wire `@api.delete("/v1/profiles")` with strict query-parameter validation and `503` busy backpressure. |
| [`src/tiny_rec/cli.py`](src/tiny_rec/cli.py) | Modify | Add `tiny-rec delete-profile --db PATH --app APP --actor KIND:ID [--dry-run] [--vacuum]`. |
| [`tests/test_profile_deletion.py`](tests/test_profile_deletion.py) | Create | End-to-end unit, HTTP contract, exotic-ID, trial-integrity, concurrent-race, CLI, and `evals` compatibility tests. |
| [`docs/api.md`](docs/api.md), [`docs/architecture.md`](docs/architecture.md), [`docs/operations.md`](docs/operations.md), [`docs/README.md`](docs/README.md), [`README.md`](README.md) | Modify | Document the 6th HTTP endpoint, `"profiles"` scope, `erasures` table, `tiny-rec delete-profile` CLI command, and physical storage hygiene. |

---

## 2. Non-Negotiable Architectural Rules

1. **Zero New Runtime Dependencies**: Keep `tiny-rec` a pure-Python 3.11 wheel using only existing dependencies and stdlib `sqlite3`.
2. **100% Backwards Compatibility**:
   - Existing `.sqlite` files opened by `store.initialize()` must upgrade transparently in place (`CREATE TABLE IF NOT EXISTS erasures ...`).
   - Read-only `python -m evals` runs (`?mode=ro`, `PRAGMA query_only=ON`) on un-upgraded `1.0.0` database snapshots must continue to work without querying `erasures`.
   - Existing `credentials.json` files without `"profiles"` must continue to load and serve all 5 existing endpoints identically; only `DELETE /v1/profiles` requires `"profiles"`.
3. **Zero Unindexed Table Scans & Zero Extra High-Volume Indexes**:
   - Every `DELETE` (and `--dry-run` `SELECT COUNT(*)`) across all 9 actor-bearing tables must execute as an indexed B-tree `SEARCH` (`O(k log N)` in the actor's own history size `k`).
   - Do **not** add a secondary index `ON impressions(app, actor)`—each `/v1/recommend` call inserts up to `1,000` rows into `impressions`, and deleting `impressions` via `(app, request_id)` from `decisions` already uses `decisions_actor` + covering index `imp_request` at zero extra serving write cost.
4. **Strict Namespace & Kind Isolation**:
   - Deleting `{"kind": "user", "id": "42"}` in `app="alpha"` (`"user:42"`) must **never** touch `"guest:42"` in `app="alpha"` or `"user:42"` in `app="beta"`.
5. **Zero-Trace Actor Erasure**:
   - After deletion commits, **zero rows** containing the qualified actor string (`"user:<id>"` or `"guest:<id>"`) may remain anywhere in SQLite. Do not write actor tombstones that retain the deleted actor ID on disk.

---

## 3. HTTP `/v1` Contract & Authentication (`openapi.yaml` & `api.py`)

### 3.1 Endpoint Shape: `DELETE /v1/profiles?kind={kind}&id={id}`

> **Why query parameters instead of `/v1/profiles/{kind}/{id}` or a JSON `DELETE` body?**
> In [`openapi.yaml`](src/tiny_rec/openapi.yaml), `Actor.id` is any `Id` (`type: string, minLength: 1`). Real host callers (including [`simulations/recommender.py`](simulations/recommender.py) with `"seed/" + user`) pass IDs containing forward slashes (`/`), double slashes (`a//b`), dot segments (`.` or `..`), spaces, `?`, `#`, or `@`. URL path routers and L7 proxies (NGINX, Envoy, ALB, Starlette) apply RFC 3986 dot-segment normalization (`/v1/profiles/user/..` → `/v1/profiles`) and inconsistent `%2F` decoding before ASGI dispatch, while HTTP proxies/clients frequently strip request bodies on `DELETE`. Query parameters (`?kind=user&id=...`) preserve **every valid `Id` string byte-for-byte** and match `DELETE /v1/documents/{document_id}?revision=N`.

| Property | Specification |
| --- | --- |
| **Method & Path** | `DELETE /v1/profiles` |
| **Required Scope** | `profiles` (expand `VALID_SCOPES` in [`src/tiny_rec/api.py`](src/tiny_rec/api.py) to `frozenset({"catalog", "policy", "recommend", "events", "outcomes", "profiles"})`) |
| **Query Parameter `kind`** | Required. `string`, `enum: ["user", "guest"]`. Must appear **exactly once**. |
| **Query Parameter `id`** | Required. `string`, `minLength: 1`. Must appear **exactly once**. |
| **Success Response (`200 OK`)** | `application/json`: `{"deleted": true}` if $\ge 1$ row across the 9 actor tables existed and was removed; `{"deleted": false}` if 0 rows existed (lazy-created actor or idempotent retry). **Never `404`**. |
| **Error Responses** | `400 invalid_request` (missing/duplicate/invalid `kind` or `id`), `401 unauthenticated`, `403 forbidden` (token lacks `"profiles"` scope), `503 unavailable` (SQLite lock timeout; safe to retry). |

> **Security Rationale for Dedicated `"profiles"` Scope**:
> An actor profile can hold backend-confirmed `occurrences` (which `"events"`-only credentials are forbidden from writing or retracting) as well as active 14-day trial enrollments. Separating `"profiles"` from `"events"` enforces least privilege so frontend/telemetry ingestion tokens cannot wipe user histories or confirmed conversions.

### 3.2 Exact OpenAPI 3.1 Additions (`src/tiny_rec/openapi.yaml`)

Add `/v1/profiles` under `paths:` and `ProfileDeleteResponse` under `components.schemas:`:

```yaml
  /v1/profiles:
    delete:
      operationId: deleteProfile
      summary: Erase all stored profile state, history and trial enrollments for an actor
      description: |
        Atomically deletes the actor's profile watermark, reversible states, rolling
        observations, confirmed outcomes, event log, issued impressions, recorded
        decisions, personal model allowlist entries and active trial enrollments
        within the authenticated app namespace. User and guest actors with the same
        ID remain isolated. Deleting an unknown or already-deleted actor is idempotent
        and returns 200 with deleted set to false.
      parameters:
        - name: kind
          in: query
          required: true
          description: Actor identity namespace (user or guest).
          schema:
            type: string
            enum: [user, guest]
        - name: id
          in: query
          required: true
          description: Host actor identifier within the chosen kind.
          schema:
            $ref: '#/components/schemas/Id'
      responses:
        '200':
          description: Actor erasure committed (or actor had no stored state).
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/ProfileDeleteResponse'
        '400':
          $ref: '#/components/responses/Invalid'
        '401':
          $ref: '#/components/responses/Unauthenticated'
        '403':
          $ref: '#/components/responses/Forbidden'
        '503':
          $ref: '#/components/responses/Unavailable'
```

And under `components.schemas:`:

```yaml
    ProfileDeleteResponse:
      type: object
      additionalProperties: false
      required: [deleted]
      properties:
        deleted:
          type: boolean
          description: True if stored rows existed for this actor and were removed.
```

### 3.3 Exact FastAPI Route Handler (`src/tiny_rec/api.py`)

1. Update line 20:
   ```python
   VALID_SCOPES = frozenset(
       {"catalog", "policy", "recommend", "events", "outcomes", "profiles"}
   )
   ```
2. Add the route inside `create_app(...)`:
   ```python
   @api.delete("/v1/profiles")
   async def delete_profile(request: Request):
       auth = authenticate(request, "profiles")
       kinds = request.query_params.getlist("kind")
       ids = request.query_params.getlist("id")
       if len(kinds) != 1 or kinds[0] not in ("user", "guest"):
           raise engine.Failure(
               400, "invalid_request", "Supply kind as 'user' or 'guest'."
           )
       if len(ids) != 1 or not ids[0]:
           raise engine.Failure(
               400, "invalid_request", "Supply a nonempty actor id."
           )
       actor = {"kind": kinds[0], "id": ids[0]}
       return await run_in_threadpool(
           tx, engine.delete_profile, auth["app"], actor
       )
   ```

---

## 4. SQLite Schema Addition & Indexed 9-Table Erasure (`store.py` & `engine.py`)

### 4.1 Per-App Monotonic Erasure Counter (`src/tiny_rec/store.py`)

Add one table to `db.executescript(...)` in `store.initialize(path)`:

```sql
CREATE TABLE IF NOT EXISTS erasures (
  app TEXT PRIMARY KEY,
  generation INTEGER NOT NULL
);
```

- Holds at most **one row per `app`** (`(app, integer)`), recording **zero actor IDs or timestamps**.
- Incremented **only** when a deletion removes $\ge 1$ row across the 9 actor tables (`no-op` deletes do not bump `erasures.generation`).

### 4.2 Exact 9-Table Deletion Sequence & Query-Plan Invariants

Let `key = actor_key(actor)` (e.g., `"user:reader-7"`). Inside the caller's write transaction (`BEGIN IMMEDIATE`), `_delete_actor(db, app, key, *, dry_run=False) -> dict[str, int]` MUST process the 9 tables in the exact order below (`impressions` **must** precede `decisions` because `impressions` resolves `request_id`s through `decisions`):

| Step | Table | `DELETE` / `SELECT COUNT(*)` SQL Predicate | Verified SQLite Index Used (`EXPLAIN QUERY PLAN`) |
| :---: | --- | --- | --- |
| **1** | `impressions` | `WHERE app = ? AND request_id IN (SELECT request_id FROM decisions WHERE app = ? AND actor = ?)` | `decisions_actor(app, actor)` → covering `imp_request(app, request_id)` |
| **2** | `decisions` | `WHERE app = ? AND actor = ?` | `decisions_actor(app, actor, surface)` |
| **3** | `events` | `WHERE app = ? AND actor = ?` | `events_actor(app, actor, surface, ...)` |
| **4** | `states` | `WHERE app = ? AND actor = ?` | `PRIMARY KEY(app, actor, document_id, key)` |
| **5** | `evidence` | `WHERE app = ? AND actor = ?` | `PRIMARY KEY(app, actor, surface, document_id, action)` |
| **6** | `occurrences` | `WHERE app = ? AND actor = ?` | `occurrences_actor(app, actor)` |
| **7** | `profiles` | `WHERE app = ? AND actor = ?` | `PRIMARY KEY(app, actor)` |
| **8** | `adaptive_actors` | `WHERE (app, surface, policy_revision, version, actor) IN (SELECT app, surface, policy_revision, version, ? FROM adaptive_trials WHERE app = ?)` | Covering `PRIMARY KEY` on `adaptive_trials(app=?)` → covering `PRIMARY KEY` on `adaptive_actors` |
| **9** | `personal_readers` | `WHERE (app, surface, policy_revision, version, actor) IN (SELECT app, surface, policy_revision, version, ? FROM vw_versions WHERE app = ?)` | Covering `PRIMARY KEY` on `vw_versions(app=?)` → covering `PRIMARY KEY` on `personal_readers` |

> [!IMPORTANT]
> **Why Steps 8 & 9 Join Through `adaptive_trials` and `vw_versions`**:
> In `adaptive_actors` and `personal_readers`, `actor` is the **5th** primary-key column `(app, surface, policy_revision, version, actor)`. A naive `WHERE app = ? AND actor = ?` scans every enrolled trial actor / personal reader in `app`. Because `rollout.apply_choice()` only inserts into `adaptive_actors` when a row exists in `adaptive_trials`, and `adaptive._start()` inserts into `vw_versions` in the same transaction as `personal_readers` (and neither parent table is ever pruned), projecting `(app, surface, policy_revision, version, :actor)` from the parent table turns both into exact 5-column primary-key point lookups!
> *(Note for synthetic unit tests: always insert the parent `adaptive_trials` or `vw_versions` row when seeding `adaptive_actors` or `personal_readers`, matching production invariants.)*

### 4.3 Reference Implementation in `src/tiny_rec/engine.py`

```python
def validate_actor(actor) -> str:
    if (
        not isinstance(actor, Mapping)
        or set(actor.keys()) != {"kind", "id"}
        or actor.get("kind") not in ("user", "guest")
        or not isinstance(actor.get("id"), str)
        or not actor["id"]
    ):
        raise Failure(
            400,
            "invalid_request",
            "Actor must specify kind ('user' or 'guest') and a nonempty string id.",
        )
    return actor_key(actor)


def _delete_actor(db, app: str, actor: str, *, dry_run: bool = False) -> dict[str, int]:
    """Delete or count all rows for a qualified actor ('user:<id>' or 'guest:<id>')."""
    if not isinstance(app, str) or not app:
        raise ValueError("app must be a nonempty string")
    kind, sep, raw_id = actor.partition(":")
    if sep != ":" or kind not in ("user", "guest") or not raw_id:
        raise ValueError("actor must be qualified as 'user:<id>' or 'guest:<id>'")

    specs = (
        (
            "impressions",
            """WHERE app=? AND request_id IN (
                   SELECT request_id FROM decisions WHERE app=? AND actor=?)""",
            (app, app, actor),
        ),
        ("decisions", "WHERE app=? AND actor=?", (app, actor)),
        ("events", "WHERE app=? AND actor=?", (app, actor)),
        ("states", "WHERE app=? AND actor=?", (app, actor)),
        ("evidence", "WHERE app=? AND actor=?", (app, actor)),
        ("occurrences", "WHERE app=? AND actor=?", (app, actor)),
        ("profiles", "WHERE app=? AND actor=?", (app, actor)),
        (
            "adaptive_actors",
            """WHERE (app,surface,policy_revision,version,actor) IN (
                   SELECT app,surface,policy_revision,version,?
                   FROM adaptive_trials WHERE app=?)""",
            (actor, app),
        ),
        (
            "personal_readers",
            """WHERE (app,surface,policy_revision,version,actor) IN (
                   SELECT app,surface,policy_revision,version,?
                   FROM vw_versions WHERE app=?)""",
            (actor, app),
        ),
    )
    counts: dict[str, int] = {}
    for table, where, params in specs:
        if dry_run:
            counts[table] = db.execute(
                f"SELECT COUNT(*) FROM {table} {where}", params
            ).fetchone()[0]
        else:
            counts[table] = db.execute(
                f"DELETE FROM {table} {where}", params
            ).rowcount
    if not dry_run and sum(counts.values()) > 0:
        db.execute(
            """INSERT INTO erasures VALUES (?,1) ON CONFLICT(app)
               DO UPDATE SET generation=generation+1""",
            (app,),
        )
    return counts


def delete_profile(db, app: str, actor: Mapping[str, str]) -> dict[str, bool]:
    """Erase all stored state and history for actor within the caller's transaction."""
    key = validate_actor(actor)
    counts = _delete_actor(db, app, key)
    return {"deleted": sum(counts.values()) > 0}
```

Also add a convenience method on `Engine`:

```python
    def delete_profile(self, db, app: str, actor: Mapping[str, str]) -> dict[str, bool]:
        return delete_profile(db, app, actor)
```

### 4.4 Tables Intentionally Untouched & Physical Disk Hygiene

1. **`feed_inventories`**: Keyed by SHA-256 of catalog generation, clustering settings, and eligible/dropped document IDs (contains no `actor` column and may be shared across actors hiding the same item). Leaving orphaned delta rows for [`tiny-rec prune`](src/tiny_rec/maintenance.py) keeps profile deletion $O(k \log N)$ and avoids breaking concurrent `recommend_concurrent` watermark checks on shared inventories.
2. **`delivery_counts`**: Stores hourly aggregate delivery status counts per `(app, surface, policy_revision, hour, status, code)` with zero actor identifiers.
3. **`scorers` & `vw_versions`**: Stores aggregate model parameters. Removing the actor from `personal_readers` immediately causes [`rollout.actor_version()`](src/tiny_rec/rollout.py) to fall back to `meta["shared_version"]`, ensuring active `personal` VW models never evaluate `|u` hashed actor-space features for a deleted actor (even if the same actor ID later returns). Operators requiring model weight rotation or physical B-tree free-page scrubbing should retrain active models and run `tiny-rec prune --vacuum` (or `tiny-rec delete-profile --vacuum`).

---

## 5. Concurrency, Trial & Background Learner Invariants

```mermaid
sequenceDiagram
    autonumber
    participant Worker as recommend_concurrent / adaptive.step
    participant Del as DELETE /v1/profiles
    participant DB as SQLite (WAL)

    Worker->>DB: BEGIN (Read Snapshot)
    Worker->>DB: Read actor state / history + erasures.generation (G)
    Worker->>DB: End read transaction (CPU scoring / VW fitting begins)
    Del->>DB: BEGIN IMMEDIATE
    Del->>DB: Indexed DELETE across all 9 actor tables
    Del->>DB: Increment erasures.generation (G -> G + 1)
    Del->>DB: COMMIT
    Worker->>DB: BEGIN IMMEDIATE
    Worker->>DB: Recheck watermarks (sees erasures.generation == G + 1 != G)
    alt recommend_concurrent
        Worker->>Worker: Discard stale draw; recompute once against clean DB
    else adaptive.step
        Worker->>Worker: Discard stale pre-deletion VW fit / trial assessment
    end
    Worker->>DB: COMMIT
```

### 5.1 Optimistic `recommend_concurrent` & `"popular"` Rowid Reuse (`src/tiny_rec/engine.py`)

In [`engine._read_recommend_state()`](src/tiny_rec/engine.py) (line 1559), `control == "popular"` records `popular_since = SELECT COALESCE(MAX(rowid), 0) FROM events`, assuming `events` is append-only. When `delete_profile` deletes rows from `events`:
1. Existing `$visible` counts on the surface can decrease without inserting any row with `rowid > :since`.
2. If the deleted actor owned the highest `rowid` in `events`, SQLite reuses that exact `rowid` on the next `INSERT INTO events`, which `rowid > :since` would miss.
3. Furthermore, if an actor had decisions on `surface="search"` (`profiles.revision == 0`, `events == 0`) while a concurrent first feed was in flight on `surface="home"`, per-surface watermarks alone wouldn't change.

**Exact Fix in [`engine._watermarks()`](src/tiny_rec/engine.py)**:
Add one primary-key column to the `SELECT` list in `_watermarks`:

```sql
          (SELECT generation FROM catalogs WHERE app=:app) AS generation,
          (SELECT generation FROM erasures WHERE app=:app) AS erasures,
```

Because `self._current(db, state)` compares the full `sqlite3.Row` tuple `current == state.watermarks`, any committed profile deletion in `app` changes `erasures` (`None → 1` or `G → G + 1`), forcing any racing `recommend_concurrent` draw in `app` to cleanly re-read once under `BEGIN IMMEDIATE`.

### 5.2 Off-Path Background Learner Race (`src/tiny_rec/adaptive.py`)

In [`adaptive.step()`](src/tiny_rec/adaptive.py), `validation.evaluate()` and `trial.assess()` execute inside a read snapshot (`BEGIN`) and release the DB lock before committing results under `BEGIN IMMEDIATE`. Without an erasure check:
- If an actor is deleted while `adaptive.step()` is fitting a `personal` VW challenger, `_start()` would **resurrect the deleted actor ID into `personal_readers`** and commit a `vw_versions.model` BLOB trained on the erased actor's history!

**Exact Fix in [`src/tiny_rec/adaptive.py`](src/tiny_rec/adaptive.py)**:
1. Add a helper:
   ```python
   def _erasures(db, app):
       row = db.execute(
           "SELECT generation FROM erasures WHERE app=?", (app,)
       ).fetchone()
       return row[0] if row else 0
   ```
2. In `adaptive.step(db, scope, now)`:
   - Inside the `BEGIN` read block, capture `erasures = _erasures(db, scope[0])`.
   - Inside the `BEGIN IMMEDIATE` verification `if (...)` guard (lines 114–126), add `or _erasures(db, scope[0]) != erasures` so any mid-fit profile erasure cleanly aborts the stale commit (it will refit on clean post-erasure data on the next tick).
3. As defense-in-depth inside `adaptive._start()`, insert into `personal_readers` only for actors still present in `decisions`:
   ```python
   db.executemany(
       """INSERT INTO personal_readers
          SELECT ?,?,?,?,? WHERE EXISTS (
              SELECT 1 FROM decisions
              WHERE app=? AND surface=? AND policy_revision=? AND actor=?)""",
       ((*scope, version, actor, *scope, actor) for actor in readers),
   )
   ```

### 5.3 Running 14-Day Canary Trials (`trial.py`) & Host A/B Experiments (`evals/causal.py`)

- In [`trial.assess()`](src/tiny_rec/trial.py) (line 97), Tiny Rec verifies `seen == assignments.keys()` (every actor in `adaptive_actors` must have at least one matching decision in `decisions`). Because Step 8 and Step 2 atomically remove the actor from **both** `adaptive_actors` and `decisions` (and Step 3 removes their `events`), `seen == assignments.keys()` continues to hold, preventing a single user's GDPR erasure from poisoning a 14-day trial with `inconsistent=True`. Sample Ratio Mismatch (`srm_p >= 0.001`) and the `>= 30` per-arm sample floor continue to protect causal validity.
- Similarly, [`evals/ledger.py`](evals/ledger.py) and [`evals/causal.py`](evals/causal.py) derive trial assignments from `decisions` and outcomes from `events`; erasing both atomically leaves zero dangling references.

### 5.4 Post-Deletion Serving & Late-Event Semantics

| Subsequent Operation | Post-Deletion Behavior |
| --- | --- |
| `POST /v1/recommend` (no `min_profile_revision` or `0`) | Served as a brand-new cold-start actor: `profile_revision: 0`, `first_feed: true`, `history_size: 0`, `seen_count: 0`, active `hide` exclusions cleared, dislikes cleared, and `personal` VW models routed to `shared_version`. |
| `POST /v1/recommend` with stale `min_profile_revision >= 1` | Returns `503 profile_watermark_unavailable` until the host clears its cached watermark (or a new event increments `profile_revision`). |
| `POST /v1/recommend` replaying an erased `request_id` | Treated as a fresh `request_id` (the prior decision row was erased). |
| `POST /v1/events` with pre-deletion `impression_token` (`$visible` or card action) | Row rejected (`status: "rejected"`, `code: "invalid_attribution"`) and **not** written because its `impressions` row was erased. |
| `POST /v1/events` with tokenless organic action (`impression_token` omitted) | Treated as new activity for a fresh profile (`profile_revision: 1`), because Tiny Rec stores zero tombstones for deleted actors. Host backends must stop forwarding organic webhooks for deleted accounts. |

---

## 6. Maintenance Module & Operator CLI (`maintenance.py` & `cli.py`)

### 6.1 `maintenance.delete_profile` (`src/tiny_rec/maintenance.py`)

Add `delete_profile` alongside `prune`:

```python
def delete_profile(
    path,
    *,
    app: str,
    actor: str,
    vacuum: bool = False,
    dry_run: bool = False,
):
    """Erase (or preview erasing) all stored rows for a qualified actor ('user:<id>' or 'guest:<id>')."""
    from .engine import _delete_actor

    if not isinstance(app, str) or not app:
        raise ValueError("Supply a nonempty app namespace.")
    kind, sep, raw_id = actor.partition(":") if isinstance(actor, str) else ("", "", "")
    if sep != ":" or kind not in ("user", "guest") or not raw_id:
        raise ValueError("Actor must be qualified as 'user:<id>' or 'guest:<id>'.")

    initialize(path)
    with closing(connect(path)) as db:
        with db:
            db.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
            counts = _delete_actor(db, app, actor, dry_run=dry_run)

        vacuumed = False
        if vacuum and not dry_run:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("VACUUM")
            vacuumed = True

    return {
        "dry_run": dry_run,
        "app": app,
        "actor": actor,
        "deleted": sum(counts.values()) > 0,
        "counts": counts,
        "vacuumed": vacuumed,
    }
```

### 6.2 `tiny-rec delete-profile` Subcommand (`src/tiny_rec/cli.py`)

Register a new subcommand in `cli.main()`:

```python
    erase = cmds.add_parser(
        "delete-profile",
        help="erase all stored profile state, events, decisions, and trial enrollments for an actor",
    )
    db_arg(erase)
    erase.add_argument("--app", required=True)
    erase.add_argument(
        "--actor",
        required=True,
        help="qualified user or guest ID, e.g. user:ada or guest:anon-1",
    )
    erase.add_argument(
        "--vacuum",
        action="store_true",
        help="checkpoint WAL and VACUUM the database file after erasure",
    )
    erase.add_argument(
        "--dry-run",
        action="store_true",
        help="report per-table row counts without modifying the database",
    )
```

Dispatch block (placed right next to `if cmd == "prune":`):

```python
    if cmd == "delete-profile":
        from .maintenance import delete_profile

        try:
            result = delete_profile(
                args.db,
                app=args.app,
                actor=args.actor,
                vacuum=args.vacuum,
                dry_run=args.dry_run,
            )
        except ValueError as exc:
            cli.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
```

Invalid `--actor` inputs (e.g. `"ada"` without `"user:"` / `"guest:"`, `"admin:ada"`, or `"user:"`) cleanly exit with argparse status code `2`.

---

## 7. Documentation Updates Checklist

Update documentation to keep every endpoint count, scope table, schema reference, and CLI guide synchronized:

1. **[`docs/api.md`](docs/api.md)**:
   - Update intro ("five-endpoint" → "six-endpoint") and add `"profiles"` to quickstart/scope descriptions (noting `"profiles"` is optional and only needed by credentials performing profile deletions).
   - Add `DELETE /v1/profiles?kind={user|guest}&id={id}` (`profiles` scope) to the HTTP Endpoint table.
   - Add a **"Delete an actor profile"** section with a `curl --url-query` example, idempotency contract (`200 {"deleted": true|false}`), post-deletion watermark reset note (`min_profile_revision`), and late tokenless organic event note.
2. **[`docs/architecture.md`](docs/architecture.md)**:
   - Update table count (`24` → `25` tables) and add `erasures` (`PRIMARY KEY(app)`) to §3.3 alongside `profiles`.
   - Note `Engine.delete_profile` / `engine.delete_profile` in §5 (Embedded In-Process Python API) and `erasures` in §2.1 watermark checks.
3. **[`docs/operations.md`](docs/operations.md)**:
   - Update CLI subcommand count (`12` → `13`) and add `delete-profile` to the Complete CLI Reference table.
   - Add a **"User data erasure (GDPR / Right to Erasure)"** subsection under *Prune and compact ledger history* explaining live `DELETE /v1/profiles` vs. `tiny-rec delete-profile --vacuum` (reclaiming WAL frames and B-tree free pages, plus `tiny-rec prune` for orphaned `feed_inventories`).
4. **[`docs/README.md`](docs/README.md)** & **[`README.md`](README.md)**:
   - Update endpoint summary tables (`5` → `6` endpoints) and table/CLI counts where cited.

---

## 8. Comprehensive Test Plan (`tests/test_profile_deletion.py`)

Create `tests/test_profile_deletion.py` covering all 7 test groups below:

1. **Full 9-Table Zero-Trace Erasure & Tenant/Kind Isolation**:
   - Populate two apps (`"one"`, `"two"`) and three actors in `"one"` (`user:target`, `guest:target`, `user:bystander`) with rows in **all 9 tables**: `profiles`, `states` (including `control: "hide"`), `evidence` (`open`/`dwell`), `occurrences` (`confirmed` outcome), `events` (`$visible`, observations, states, outcomes), `impressions`, `decisions`, `adaptive_actors` (enrolled in a running trial), and `personal_readers` (registered on a `vw_versions` row).
   - Call `DELETE /v1/profiles?kind=user&id=target` for `app="one"`.
   - Assert response is `200 {"deleted": True}`.
   - Assert **0 rows** remain for `(app="one", actor="user:target")` across every one of the 9 tables, while `guest:target` in `"one"`, `user:bystander` in `"one"`, and `user:target` in `"two"` retain 100% of their rows untouched.
   - Repeat `DELETE /v1/profiles?kind=user&id=target` and assert idempotent `200 {"deleted": False}` (and assert `erasures.generation` stayed at `1` on the no-op retry).
2. **Authentication, Least-Privilege Scope & Query Validation**:
   - Missing/bad token → `401 unauthenticated`.
   - Token with `["catalog", "policy", "recommend", "events", "outcomes"]` (every scope *except* `"profiles"`) → `403 forbidden`.
   - Invalid query shapes: missing `kind`, missing `id`, `id=""`, `kind="admin"`, duplicate `?kind=user&kind=guest`, duplicate `?id=a&id=b` → `400 invalid_request`.
   - SQLite busy/locked connection → `503 unavailable`.
3. **Exotic Actor IDs Round-Trip**:
   - Parameterize over tricky valid `Id` strings: `"seed/reader-1"`, `"a//b/c"`, `"."`, `".."`, `"../admin"`, `"user?x=1&y=2#frag"`, `"name with spaces"`, `"user:colon"`, and `"用户-7"`.
   - Ingest an event + recommendation for each, delete via `client.delete("/v1/profiles", params={"kind": "user", "id": raw_id})`, and assert `200 {"deleted": True}` and `0` surviving rows.
4. **Post-Deletion Serving, Watermarks, Late Events & Personal VW Fallback**:
   - Verify previously `hide`-excluded items immediately reappear on the next `POST /v1/recommend`, `profile_revision == 0`, `audit["feed"]["first_feed"] is True`, `audit["feed"]["seen_count"] == 0`, and dislikes no longer repel twin items.
   - Verify passing old `min_profile_revision: 2` after deletion returns `503 profile_watermark_unavailable`.
   - Verify late `POST /v1/events` carrying a pre-deletion `impression_token` (`$visible` or `save`) returns row `status: "rejected", code: "invalid_attribution"` and leaves `profiles` empty.
   - Verify an actor previously in `personal_readers` on an active `personal` VW model automatically falls back to `shared_version` (`audit["feed"]["reader_fallback"] == "shared"`) if they request a new feed after deletion.
5. **14-Day Running Canary Trial Integrity (`trial.assess`)**:
   - Start an `adaptive` 14-day trial (`tests/test_adaptive.py` pattern), enroll 80 actors across challenger and control with organic/linked outcomes, delete 2 enrolled actors (1 challenger, 1 control) via `engine.delete_profile`, attest all-channel coverage, run `adaptive.tick` past `ends + horizon`, and assert the trial concludes cleanly (`"promoted"` or `"rejected"`, **not** `"inconclusive"` with `inconsistent=True`).
6. **Deterministic Concurrent Race Tests**:
   - **Race A (`recommend_concurrent` vs `delete_profile`)**: Monkeypatch `core._compute_recommend` (as in `tests/test_recommend_transactions.py`) to run `engine.delete_profile` after the WAL read snapshot closes and before `BEGIN IMMEDIATE`:
     - Subcase 1: Racing draw for the deleted actor recomputes once under the writer lock and returns `profile_revision == 0` with previously hidden items restored.
     - Subcase 2: Racing draw for *another* actor on a `control == "popular"` surface where the deleted actor owned the highest-`rowid` `$visible` event detects `erasures` watermark change and recomputes post-deletion popularity counts accurately.
   - **Race B (`adaptive.step` vs `delete_profile`)**: Monkeypatch `adaptive._work` to delete a returning `reader`'s profile after `validation.evaluate` finishes its read snapshot and before `adaptive.step` acquires `BEGIN IMMEDIATE`; assert `adaptive.step` aborts the stale write (`vw_versions` count unchanged and `personal_readers` contains **0** rows for the deleted actor).
7. **CLI `tiny-rec delete-profile` & `evals report` Compatibility**:
   - Run `cli.main(["delete-profile", "--db", ..., "--app", "one", "--actor", "user:target", "--dry-run"])` → verify JSON counts match actual rows and DB is untouched.
   - Run live `delete-profile` with `--vacuum` → verify `deleted: true`, `vacuumed: true`, and repeat `--dry-run` shows all zeros and `deleted: false`.
   - Verify invalid `--actor bad` exits with code `2`.
   - Run `evals.ledger.evaluate` (`python -m evals report`) on the post-deletion database and assert clean execution with zero errors.

---

## 9. Mandatory Verification Gate

Before considering the implementation complete, all commands below must pass cleanly from the repository root:

```sh
# 1. Full test suite (all existing tests + tests/test_profile_deletion.py)
uv run --locked --group eval pytest -q

# 2. Linting and static type checking
uvx ruff check src evals examples simulations tests
uvx ty check src evals examples simulations tests

# 3. Offline evaluation regression gates (when Granite ONNX is cached locally)
uv run --locked --group eval python -m evals cases --gates evals/gates.json --output /tmp/cases-del.json
uv run --locked --group eval python -m evals hybrid --gates evals/hybrid-gates.json --output /tmp/hybrid-del.json
uv run --locked --group eval python -m evals adaptive --split validation --gates evals/adaptive-gates.json --output /tmp/adaptive-del.json

# 4. Package build & working tree check
uv build
git status --short
```
