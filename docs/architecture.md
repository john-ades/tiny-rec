# System Architecture & Internals

This document details the internal architecture, module boundaries, dataflow, transactional SQLite schema, binary storage formats, caching invariants, and concurrency model of **Tiny Rec (`1.0.0`)**.

---

## 1. Architectural Overview

Tiny Rec is designed as a **stateful personalization and experimentation sidecar** (or embedded in-process engine) for trusted application backends. Rather than bundling heavy neural encoders or distributed coordination services (Redis, Kafka, external vector databases), Tiny Rec unifies the vector and relational graph catalog, user preference state, impression ledger, propensity audit log, and model registry inside **one transactional SQLite database in Write-Ahead Logging (`WAL`) mode** per shard—scaling vertically to $10^6+$ items per shard in `< 1 GiB` RAM, concurrently across CPU cores via lock-free WAL snapshots, and horizontally across shared-nothing tenant/cohort shards behind stateless L7 HTTP routing.

```mermaid
flowchart TD
    subgraph Entrypoints["Entrypoints & Interfaces"]
        HTTP["FastAPI HTTP Layer\n(tiny_rec.api)"]
        CLI["Operator CLI\n(tiny_rec.cli)"]
        PY["Embedded Python API\n(tiny_rec.Engine)"]
        EVAL["Read-Only Evaluation Suite\n(evals.*)"]
    end

    subgraph Core["Core Serving & State Engine"]
        ENG["Catalog, Profile & Event Engine\n(tiny_rec.engine)"]
        VEC["Space Validation & Binary Codec\n(tiny_rec.vectors)"]
        ROUT["Dense-First & Shadow Router\n(tiny_rec.routing)"]
        RET["Multi-Space Hybrid Retriever\n(tiny_rec.retrieval)"]
        GRAPH["Graph Index and Walk\n(tiny_rec.graph, tiny_rec.graph_walk)"]
        FEED["Clustering, Masks & Diversity\n(tiny_rec.feed)"]
        RANK["Plackett-Luce / VW Slate Ranker\n(tiny_rec.ranking)"]
    end

    subgraph Learning["Off-Path Learning & Rollout Governance"]
        LEARN["10s Implicit Visit Scorer\n(tiny_rec.learning)"]
        SIG["Supervised VW Signal Predictor\n(tiny_rec.signals)"]
        BAND["VW Lifecycle & Attribution\n(tiny_rec.bandit)"]
        VAL["Temporal Split & Ablation Screener\n(tiny_rec.validation)"]
        ADAPT["Background Lease Worker\n(tiny_rec.adaptive)"]
        ROLL["Canary Assignment & Recovery\n(tiny_rec.rollout)"]
        TRIAL["ITT Guardrail Evaluator\n(tiny_rec.trial & comparison)"]
        MAINT["Ledger Pruning & Profile Deletion\n(tiny_rec.maintenance)"]
    end

    DB[("SQLite WAL Store\n(tiny_rec.store)")]

    HTTP --> ENG
    HTTP -.->|"5-min Lifespan Tick"| ADAPT
    CLI --> ENG
    CLI --> BAND
    CLI --> LEARN
    CLI --> ROLL
    CLI --> MAINT
    PY --> ENG
    EVAL -.->|"URI ?mode=ro\nquery_only=ON"| DB

    ENG --> VEC
    ENG --> ROUT
    ENG --> FEED
    ENG --> RANK
    ENG --> LEARN
    ENG --> ROLL
    ENG --> GRAPH
    RET --> GRAPH
    RANK --> RET
    RANK --> FEED
    RANK --> SIG
    ADAPT --> VAL
    ADAPT --> TRIAL
    VAL --> SIG
    VAL --> BAND
    TRIAL --> ROLL

    ENG --> DB
    BAND --> DB
    LEARN --> DB
    ADAPT --> DB
    MAINT --> DB
```

### Module Inventory (`src/tiny_rec/`)

| Module | Lines | Primary Responsibility |
| --- | ---: | --- |
| [`__init__.py`](../src/tiny_rec/__init__.py) | 18 | Package version (`1.0.0`) and lazy public exports (`create_app`, `Engine`, `Failure`). |
| [`api.py`](../src/tiny_rec/api.py) | 276 | FastAPI server, `/healthz` storage liveness probe, bearer scope authentication, streaming payload-size enforcement (`16 MiB`), finite-JSON + Draft 2020-12 OpenAPI validation, lock-free threadpool recommendation dispatch (`recommend_concurrent`), and `503` lock backpressure. |
| [`openapi.yaml`](../src/tiny_rec/openapi.yaml) | 881 | Authoritative OpenAPI 3.1 contract loaded at runtime to validate every `/v1/*` request and served at `/openapi.json`. |
| [`cli.py`](../src/tiny_rec/cli.py) | 378 | `tiny-rec` command-line interface covering all 13 subcommands plus `--vector-dtype` and `--ivf-min-docs` serving options. |
| [`store.py`](../src/tiny_rec/store.py) | 174 | Weakref-capable SQLite `Connection` factory (`WAL`, `foreign_keys=ON`, `busy_timeout=30000`, `synchronous=NORMAL`), canonical JSON serialization (`allow_nan=False`), transparent `zlib` audit decompression, SHA-256 digests, and idempotent initialization of 27 core tables and 2 scorer tables. |
| [`engine.py`](../src/tiny_rec/engine.py) | 2,352 | Columnar `CatalogSegment` & `Base + Delta` incremental `Catalog` (`catalog_changes`, `SAVEPOINT`-safe private snapshots, flyweight `DocView`/`CatalogDocSequence` views), two-phase optimistic `recommend_concurrent` (`_watermarks`), two-timescale profile compression (`_compress_positives`), reversible event state machines and atomic profile deletion. |
| [`vectors.py`](../src/tiny_rec/vectors.py) | 354 | App-scoped embedding space registry, overflow-safe float64-to-float32 L2 normalization, compact binary blob codec, zero-copy `buffer_rows` streaming decoder, legacy 384-d space isolation (`__tiny_rec_legacy_384__`), symmetric part centers, and `<f2 + inv_norm`-aware tiled `128 × 512` ColBERT MaxSim. |
| [`retrieval.py`](../src/tiny_rec/retrieval.py) | 2,232 | Columnar `DenseIndex`, CSR/CSC `SparseIndex`, CSR `MultivectorIndex`, `CompositeSpaceIndex`, in-place cycle-permuted `SphericalIVF` (`IVF-Flat`), `8,192`-row L2-tiled `float16 → float32` BLAS scoring, exact `O(N)` 2048-bin histogram cone calibration, parallel `_pool_tiles` temperature-gated ($\tau = 0.06$) pooling, tie-exact `_top_k_stable`, and two-stage cascade/adaptive expansion. |
| [`graph.py`](../src/tiny_rec/graph.py) | 675 | Immutable CSR `GraphIndex` (`int32` / `float16\|float32` + `rounded` degree bitmask), signed-code `Base + Delta` `CompositeGraphIndex` overlay, auto-interned latent bridge vertices, and L2-normalized top-64 Adamic-Adar neighborhood centers. |
| [`graph_walk.py`](../src/tiny_rec/graph_walk.py) | 207 | Dual-channel level-synchronous Forward-Push (`ACL-RPPR`, $\alpha=0.30, \varepsilon=1.5\times 10^{-4}, K \le 6$), cardinality-guarded `MAX_WALK_EDGES = 16,384` admission, $\beta=0.35$ popularity debiasing, and lexically tie-broken multi-hop-first `via_document_id` provenance. |
| [`routing.py`](../src/tiny_rec/routing.py) | 86 | `O(1)` columnar surface strategy resolution (`dense`, `weighted`, `blend`, `fallback`, `cold`), automatic `adaptive_state` registration on new unweighted surfaces, and post-selection `shadow_signals` measurement on up to 64 selected slots. |
| [`feed.py`](../src/tiny_rec/feed.py) | 1,102 | `Settings` and `Selection` dataclasses, `B = 512` blocked `SGEMM` leader clustering (`spaces-cosine-v2` with ULP-borderline replay), `InventoryPlan` & `DeltaGroupMap` (`~101 B` hide-delta `feed_inventories`), deterministic experiment hashing, candidate novelty annotation, and plausible-rival slot masks (`_plausible_mask`). |
| [`ranking.py`](../src/tiny_rec/ranking.py) | 1,166 | Tie-exact `O(N)` vectorized `_shortlist` (per-interest representatives, discovery reservations, cluster leaders, IVF contender screening), sequential slot drawing (`_epsilon_draw`, VW `--ccb_explore_adf`, or VW signal utility), MMR discovery penalties, thread-local VW `Workspace` caching (`_get_thread_workspace`), and multi-pass L2 CCB training. |
| [`signals.py`](../src/tiny_rec/signals.py) | 203 | Supervised VW logistic action prediction (`signals` and `personal` modes), residual `prior` anchoring, cross-space concordance features, hierarchical `PERSONAL_SCALE = 0.22` reader crosses, and Linear-PAL `|b` display-position debiasing (`serializer = 2`). |
| [`learning.py`](../src/tiny_rec/learning.py) | 602 | Leak-free 10-second `as-of` visit feature snapshots (`visit-at-10s-v1`), unified cross-surface objective acquisition resolution (`objective_facts`, `acquisitions`), merged telemetry coverage intervals, and median-actor-weighted scikit-learn L2 Logistic Regression. |
| [`bandit.py`](../src/tiny_rec/bandit.py) | 239 | Closed-window impression-to-outcome attribution (`_rewards`), `personal_readers` allowlist registration on manual `personal` fits, and versioned VW model training, listing, promotion, and parent rollback. |
| [`validation.py`](../src/tiny_rec/validation.py) | 232 | Strict temporal cutoff splitting (`np.nextafter`), as-of label reconstruction, leave-one-space-out ablation screening, actor-cluster bootstrap gates, cohort non-regression checks, and thread-local incumbent evaluation. |
| [`adaptive.py`](../src/tiny_rec/adaptive.py) | 196 | FastAPI lifespan background monitor (5-minute poll, 1-hour surface cooldown, 1-hour single-writer lease), snapshot training off the HTTP path, and optimistic concurrency + erasure verification before publishing trials or promotions. |
| [`rollout.py`](../src/tiny_rec/rollout.py) | 319 | Lock-free read-snapshot trial planning (`plan_choice`) and write-time atomic commit (`apply_choice`) for 14-day 10% canary trials, out-of-order request timestamp protection, `register_readers`, automatic and manual personal-to-shared fallback, `freeze`/`status`, and one-step `recover`. |
| [`trial.py`](../src/tiny_rec/trial.py) | 128 | Post-trial Intention-to-Treat (ITT) all-channel outcome aggregation and operational guardrails (`p95_ms`, `fill`, `negative_rate`, arm consistency). |
| [`comparison.py`](../src/tiny_rec/comparison.py) | 71 | Shared statistical primitives: exact binomial Sample Ratio Mismatch (`srm_p`), two-sided Welch's $t$-test 95% CI, 80%-power Minimum Detectable Effect (`mde80`), equivalence margins, and 500-draw paired actor-cluster bootstrap intervals. |
| [`maintenance.py`](../src/tiny_rec/maintenance.py) | 265 | Profile deletion and dry runs, bounded-memory (`500`-row batched) pruning of matured `decisions`, `impressions`, and unreferenced `feed_inventories`, incremental `blobopen` prefix resolution for transitive base inventory protection, `zlib` audit compaction, and optional WAL `VACUUM`. |

---

## 2. Request & Event Dataflow

### 2.1 Recommendation Request Lifecycle (`POST /v1/recommend`)

HTTP requests use `Engine.recommend_concurrent`. Each worker reads a consistent SQLite snapshot and keeps references to the immutable catalog arrays. The worker ends the read transaction before clustering, retrieval, VW inference and serialization. Embedded callers retain control of the single transaction around `Engine.recommend(db, app, body, now)`.

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host Backend
    participant API as tiny_rec.api
    participant Eng as tiny_rec.engine
    participant Ret as retrieval + routing
    participant Rank as feed + ranking
    participant DB as SQLite (WAL)

    Host->>API: POST /v1/recommend (Bearer token)
    API->>API: Verify 'recommend' scope, <=16 MiB body, OpenAPI schema
    API->>Eng: recommend_concurrent(open_db, app, body, now)
    Eng->>DB: BEGIN
    Eng->>DB: Read policy, request ID, profile, catalog and erasure generations
    alt Matching retry within 24h and selected items still eligible at pinned revisions
        Eng->>DB: End read transaction
        Eng-->>Host: Replay exact stored response
    else Conflict, superseded decision or missing profile revision
        Eng->>DB: End read transaction
        Eng-->>Host: HTTP 409 or 503
    else New draw
        Eng->>DB: Read history, inventory, active models and trial assignment
        Eng->>DB: End read transaction
        Eng->>Rank: Resolve clusters and prepare feed
        Eng->>Ret: Score eligible documents and shortlist
        Eng->>Rank: Draw slots and compute any shadow signals
        Eng->>Eng: Mint tokens and serialize response and audit
        Eng->>DB: BEGIN IMMEDIATE
        Eng->>DB: Recheck request ID and snapshot inputs
        alt Inputs unchanged
            Eng->>DB: Apply rollout actions, store inventories, impressions and decision
        else Concurrent winner or changed inputs
            Eng->>Eng: Recheck replay or draw once in this write transaction
        end
        Eng->>DB: COMMIT on success, ROLLBACK on error
        Eng-->>Host: Return committed response or error
    end
```

The commit checks the app's catalog and erasure generations, policy and profile revisions, effective actor event count, first-feed status, active VW and logistic versions, automation state, running trial and assignment. A visibility event can change exposure history without changing the profile revision. Popularity controls also check for new visible impressions from other actors on the same surface. If maintenance pruned an inventory used by the draw, the retry rebuilds it.

A change to `erasures.generation` invalidates every in-flight draw for the app. Popularity controls also check the erasure generation of the app that owned the highest event row ID in the snapshot. This catches a new exposure even if a deletion in another app freed that row ID for reuse. The worker recomputes once under the writer lock. The adaptive learner checks the same generation before publishing a fit or trial assessment and discards stale results.

Trial enrollment, freezing, model recovery and new inventory rows become durable with the winning decision. A retry that finds a committed request ID applies the same fingerprint, expiration, eligibility and revision checks as a normal replay. A stale draw never publishes its tokens.

### 2.2 Event Ingestion & Reversible Attribution (`POST /v1/events`)

Event batches validate against `EventBatch` at the HTTP boundary before opening a write transaction. Once inside `engine.ingest`, row-level validation ensures a malformed or stale sibling event never drops valid events in the same batch:

1. **App-Scoped Event Idempotency**: Each `event_id` is fingerprinted with `SHA-256([actor, surface, policy_revision, session_id, event])`. Exact retries return `status: "duplicate"`; payload mismatches return `status: "rejected", code: "event_id_conflict"`.
2. **Strict Token Attribution**: If `impression_token` is present (mandatory for `$visible`), Tiny Rec joins `impressions` and `decisions` to verify exact match on `(token, app, actor, surface, policy_revision, document_id)` and checks `decision.created <= event.occurred` (rejecting premature timestamps as `invalid_attribution`). Tokenless events are treated as **organic** activity: they update the actor's profile and count toward all-channel trial outcomes, but cannot claim credit for a card display.
3. **Three-Tier Action State Machine**:
   - **Observations (`kind: "observation"`)**: Tracked per `(app, actor, surface, document_id, action)` in `evidence` over rolling 24-hour windows (`EVIDENCE_WINDOW = 86400s`). `presence` contributes `weight` once per window; `maximum` scales `min(value / saturates_at, 1.0) * weight` and updates `evidence` only when a higher peak arrives within the window.
   - **Reversible States (`kind: "state"`)**: Tracked per `(app, actor, document_id, key)` in `states` ordered by `state_revision`. Lower revisions are `ignored` (`state_already_superseded`); equal revisions with opposite Boolean `value` are `rejected` (`state_revision_conflict`). Setting `value: false` removes the state's preference contribution, allowing underlying 24-hour implicit `evidence` or confirmed `occurrences` to resurface naturally! Crucially, `control: "hide"` sets `hide = 1`, excluding the item from future slates while **retaining its signed `weight` in the actor's taste profile** (so hiding a purchased item still boosts similar items, whereas hiding a disliked item repels similar items).
   - **Confirmed Outcomes (`kind: "outcome"`)**: Requires both `events` and `outcomes` scopes on the bearer token. Tracked per `(app, action, occurrence_id)` in `occurrences` ordered by `occurrence_revision` with `status` in `{"confirmed", "retracted"}`.
4. **Precedence in `engine.profile()`**: For each document in an actor's history, Tiny Rec sums active 24-hour `evidence` (or replaces an observed visit's fixed sum with the active 10-second `learning` logistic scorer contribution if promoted), overrides with summed confirmed `occurrences` if present, and overrides with active `states` (`value = 1`, ordered by `abs(weight), weight DESC, key`), clipping final per-document affinity to `[-1.0, +1.0]`.

---

## 3. Transactional SQLite Schema Reference

`store.initialize(path)` creates 27 core tables and calls `learning.init_learning` to create 2 scorer tables. All 29 tables share a single SQLite file configured with `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=30000`, and `PRAGMA synchronous=NORMAL`.

### 3.1 Catalog, Vector Spaces & Policies

| Table | Primary Key | Purpose & Key Columns |
| --- | --- | --- |
| `documents` | `(app, id)` | Live documents and tombstones. Stores `revision`, SHA-256 `fingerprint` of the unnormalized write body, JSON `body` (`visibility`, `metadata`, optional `graph_spaces`, or `NULL` when withdrawn), binary `vectors` BLOB, `vector_layout` JSON descriptor, and legacy `length`. |
| `published` | `(app, id)` | Immutable first-publication Unix timestamp (`created`), written via `INSERT OR IGNORE` only when a non-tombstone document body first arrives. Survives subsequent revisions and pre-arrival tombstones. |
| `embedding_spaces` | `(app, space)` | Permanent per-app space registry locking `kind` (`dense`, `sparse`, `multivector`, `graph`) and `width` (`0` for `sparse` and `graph`, column dimension $D \ge 1$ otherwise). |
| `catalogs` | `(app)` | The `generation` counter advances once per applied document change, edge batch or legacy claim to invalidate cached snapshots. |
| `catalog_changes` | `(app, generation)` | Changed document ID, or `\x00edges` for an independent batch. |
| `graph_edges` | `(app, space, source_id, relation, target_id)` | Current edge revision, fingerprint, forward and reverse weights, `alive` flag, owner (`doc` or `edge`) and nullable `deleted_at`. A partial index on `(app, deleted_at)` supports [tombstone cleanup](operations.md#edge-tombstone-retention). |
| `graph_changes` | `(app, generation, space, source_id, relation, target_id)` | Changed triples for both document and standalone writes. Every 256 generations the engine trims both journals to 4,096 generations. A legacy claim clears both for that app. |
| `policies` | `(app, surface, revision)` | Immutable canonical JSON `body` of every published surface policy revision. |
| `dense_defaults` | `(app, surface)` | Marker table recording surfaces created on `>= 0.2` so omitted `feed.dense_first` defaults to `True` while preserving pre-upgrade `blend` behavior on migrated surfaces. |
| `feed_inventories` | `(id)` | A full snapshot stores a compressed JSON array of `[doc_id, revision, cluster_group, published_ts]` keyed by `SHA-256([app, generation, space_weights, "spaces-cosine-v2", vector_dtype, similarity, cluster_field, eligible_ids_digest])`. A public subset can store a compressed object with `base`, `drop` and `patch` keyed by `SHA-256(["delta-v1", base_key, sorted_dropped_ids])`. Both use `zlib`. |

### 3.2 Binary Vector Encoding (`documents.vectors` & `vector_layout`)

To avoid JSON parsing overhead on catalog loads and cut per-document storage by ~78% (`9,630 → 2,121` bytes for 384-d items), `vectors.encode` packs all numeric parts of a document into a single contiguous little-endian binary `BLOB` accompanied by a compact JSON `vector_layout` tuple list `[[space_id, kind, width, lengths], ...]`:

- **Dense (`kind = "dense"`)**: Each part is L2-normalized in `float64` (pre-scaled by `max(abs(x))` to prevent underflow/overflow) and stored as `width` contiguous `<f4` (32-bit IEEE float, 4 bytes/coord) values (`length = 1`).
- **Multivector (`kind = "multivector"`)**: Each part with $L$ rows is row-wise L2-normalized and stored as $L \times \text{width}$ contiguous `<f4` values (`length = L`).
- **Sparse (`kind = "sparse"`)**: Zero weights are stripped, remaining coordinates are sorted by index, validated in $[0, 2^{63}-1]$ and float32 range, and packed as $L$ `<i8` (64-bit signed integer, 8 bytes) term indices followed immediately by $L$ `<f4` (4 bytes) float32 weights (`12 * L` bytes per part).

Graph parts keep their declared space IDs in `documents.body` and their relationships in `graph_edges`. A graph-only document has an empty vector blob and `vector_layout = "[]"`. Existing numeric layouts need no conversion.

### 3.3 Decisions, Impressions, Events & Profile State

| Table | Primary Key | Indexes & Operational Role |
| --- | --- | --- |
| `profiles` | `(app, actor)` | The `revision` watermark increases whenever an event mutates `evidence`, `states` or `occurrences`. Deleting the profile resets it to zero. |
| `erasures` | `(app)` | A monotonic `generation` counter advances once per deletion that removes rows. It stores no actor ID or timestamp. Initialization adds this table to existing databases. |
| `decisions` | `(app, request_id)` | Indexes: `decisions_scope(app, surface, policy_revision, created)`, `decisions_actor(app, actor, surface)`. Stores request `fingerprint`, canonical `response` JSON, `audit` (UTF-8 JSON text for `<24h` decisions; `zlib`-compressed `BLOB` after `prune --compact-audits`), and active `vw_version`. |
| `impressions` | `(token)` | Index: `imp_request(app, request_id)`. Maps 192-bit URL-safe `impression_token` to `(app, request_id, actor, surface, policy_revision, document_id, context, doc_length)`. |
| `events` | `(app, event_id)` | Indexes: `events_token`, `events_scope`, `events_actor`, `idx_learning_events`. Event log recording both client `occurred` time and server `received` time, `effective` (`1` if `accepted`, `0` if `ignored`), payload `fingerprint`, and linked `token`. |
| `states` | `(app, actor, document_id, key)` | Materialized latest reversible state (`revision`, Boolean `value`, signed `weight`, Boolean `hide`). |
| `occurrences` | `(app, action, id)` | Index: `occurrences_actor(app, actor)`. Materialized latest confirmed/retracted backend outcomes (`revision`, `status`, `weight`). |
| `evidence` | `(app, actor, surface, document_id, action)` | Rolling 24-hour observation accumulator (`origin`, `peak` fraction in $[0,1]$, effective `weight`, `visit_id`, `policy_revision`). |
| `delivery_counts` | `(app, surface, policy_revision, hour, status, code)` | Hourly telemetry counters (`hour = int(now // 3600)`) tracking `accepted`, `duplicate`, `ignored/*`, and `rejected/*` event rates. |

### 3.4 Coverage, Model Registry & Autonomous Rollouts

| Table | Primary Key | Purpose |
| --- | --- | --- |
| `coverage` | `(app, surface, start, end)` | Operator-attested closed intervals (`end >= start`) during which surface `$visible` displays and linked objective events were completely captured. |
| `experiment_coverage` | `(app, surface, revision, start, end)` | Stronger attestation required for causal trial analysis and automatic promotion: certifies complete capture of target outcomes across **all app channels**, including organic non-feed activity. |
| `scorers` | `(app, surface, policy_revision, version)` | Trained 10-second visit logistic regression artifacts (`visit-at-10s-v1` unscaled coefficients, intercept, training `base_rate`, and parent `incumbent` version). |
| `scorer_activations` | `(seq)` | Append-only activation log (`idx_scorer_active` descending) identifying the currently active logistic visit scorer (`0` = fixed policy weights). |
| `vw_versions` | `(app, surface, policy_revision, version)` | Binary Vowpal Wabbit workspace `BLOB` (`model`) and JSON `diagnostics` (`mode` in `{"ccb", "signals", "personal"}`, `feature_version`, `parent_version`, `signals` spec, validation report). |
| `vw_active` | `(app, surface, policy_revision)` | Currently promoted VW version for serving (`0` / absent = content prior). |
| `adaptive_state` | `(app, surface, policy_revision)` | Autonomous learner control state: `frozen` flag, `last_fit` timestamp, `last_count` of eligible decisions, single-writer `lease` token + `expires`, and latest JSON diagnostic `report`. |
| `adaptive_trials` | `(app, surface, policy_revision, version)` | Partial unique index `one_adaptive_trial WHERE status='running'`. Tracks 14-day canary trials (`parent` VW version, pinned `logistic` version, `started`, `ends`, `horizon`, `status`, and Welch/guardrail `result`). |
| `adaptive_actors` | `(app, surface, policy_revision, version, actor)` | Sticky actor enrollment record (`enrolled` timestamp, `treatment` in `{0, 1}`) fixed on the actor's first eligible decision during the trial window. |
| `personal_readers` | `(app, surface, policy_revision, version, actor)` | Automatic personal models admit returning actors with at least 10 prior eligible decisions. Manual personal models register the actors in their training examples. Unlisted actors use the shared version or the manual model's shared features. |

---

## 4. In-Memory Caching, Thread Safety & Concurrency

Tiny Rec achieves low-millisecond p95 latency (`~0.9–3.3 ms` warm dense across `1k–10k` items) without external caches through four carefully scoped in-memory structures:

1. **Generation-Keyed `Catalog` Snapshot (`Engine.cache`)**:
   - Protected by `Engine.lock` (`threading.RLock`), `Engine.catalog(db, app)` checks `SELECT generation FROM catalogs WHERE app=?` (a single primary-key lookup) on every request.
   - The initial load sizes an immutable base segment from metadata and vector layouts, then streams SQLite blobs into the arrays. Lightweight document views expose metadata and vector blocks on demand.
   - On a generation change, the engine checks the log for contiguous coverage and reads only changed IDs. Replaced and deleted base rows are masked. Live changes and unchanged rows from the previous delta form a new sorted segment. Retrieval combines both segments in document ID order before normalizing scores.
   - A missing log entry, a gap over 4,096 generations, more than `max(512, floor(0.02 × base_count))` changed document IDs or more than `max(2048, floor(0.05 × base_edges))` edge changes triggers a fresh load on the next catalog read. Older snapshots remain valid for their readers.
   - Embedded callers can read their own uncommitted updates. Those snapshots stay private to the connection. SQLite rolls back a temporary cache marker with the transaction or savepoint, so reusing a generation after rollback cannot revive a discarded snapshot.
   - Dense and multivector matrices default to `float16`. Scoring applies a `float32` inverse norm for each quantized row. Set `Engine(vector_dtype="float32")` to keep the original precision in memory. Both modes use read-only NumPy arrays and store sparse parts and term postings in compressed row and column formats (CSR and CSC).
   - Public space counts, tag postings and ID lookups let routing and context scoring operate on the eligible rows. Hidden items and allowlists change the row selection without copying the embedding matrix.
   - Exhaustive dense scoring reads up to 8,192 parts per tile in eligible order, carrying maxima across tile boundaries for multipart documents. Large batches use up to four workers for independent row reductions. The workers share read-only scores and write disjoint ranges. They never touch SQLite or the sampling RNG.
   - The exact 30th percentile uses a histogram to identify the bins containing the two neighboring ranks, then partitions only those values. Tile buffers are bounded. The score matrix still takes four bytes per eligible row per dense reference in a batch of up to 32, in addition to the per-document signals.
   - **Zero Cross-User Contamination Invariant**: Request-time actor history (`seen`, `interacted`, `interests`, `seeds`) is isolated strictly inside ephemeral `feed.Selection` objects and never mutates any dictionary or array in `Catalog`.
   - Single-part dense spaces with at least `ivf_min_docs` members get a spherical IVF-Flat partition at full load or compaction. Deterministic spherical k-means trains up to 2,048 centroids on a strided sample. The builder reorders the matrix and inverse norms in bounded blocks. A pair of row maps keeps catalog lookup and exact scoring in document order. Each list is contiguous and internally sorted by document row.
   - In `cascade`, each positive reference proposes its nearest 8% of lists (at least 24), and each dislike proposes half as many (at least 12). Negative-only searches also include distant lists. Background lists supply discovery candidates. The probe expands when eligibility filtering leaves too few rows. Every eligible delta row is scored. A separate sample of up to 4,096 eligible rows in document order supplies the cone baseline. Only the scalar outputs are reordered for evidence lookup.
   - `exact` always scans every comparable eligible row. With the default threshold, 18,750 or fewer eligible rows also use exact retrieval. Explicitly lowering the build threshold scales the small-index scan cutoff and the probe fill target down so small indexes can be exercised. A single dense space can use IVF alongside any number of graph spaces. Each graph walk runs first. The dense scorer adds every graph hit with a dense vector to the probe, including hits proposed by an adaptive graph channel. It scores those vectors with the same cosine, calibration sample and dislike logic as the rest of the probe. The adaptive channel only affects the proposal set until the VW rerank. Other combinations of first-stage channels and adaptive proposals from sparse or multivector spaces use exhaustive dense evidence.
2. **Decision-time inventory caches**
   - `Engine.base_groups` keeps up to eight public inventories. `Engine.groups` separately keeps up to 32 subset inventories. Both evict the least recently used entry and check that the app's inventory row still exists in the current transaction before reusing it.
   - An unfiltered public request hiding up to 10% of public IDs shares the base label map and integer cluster codes. The subset maps eligible positions past the dropped rows and applies any label changes. Allowlists, larger exclusions and public `eligibility.tags` filters use complete subset snapshots. Tag filters combine metadata postings by union within a field and intersection across fields. They preserve the authorized seed set.
   - The engine recomputes the eligible partition when an excluded leader has surviving followers or an exclusion could change a borderline cosine comparison. It records only changed labels. `feed.load_inventory(db, app, key)` reconstructs historical rows from the stored data, including revisions and publication times.
   - The shortlist finds the score cutoff by partitioning and takes ties in the request's original random order. If the leading candidates miss an interest or a diversity group, the search expands to the eligible rows.
3. **Worker-local Vowpal Wabbit workspaces**
   - Serving and validation use `ranking._get_thread_workspace`. Each worker caches its two most recently used models by immutable model bytes. Workers can predict concurrently without sharing VW's mutable example buffers.
   - Eviction finishes the native workspace. Finalizers release the remaining workspaces on thread exit or at interpreter shutdown.
4. **SQLite concurrency and background training**
   - FastAPI runs synchronous storage handlers in Starlette's threadpool. Catalog, policy and event writes start with `BEGIN IMMEDIATE`. Recommendations acquire that lock for validation and persistence, including the occasional retry. SQLite uses a 30-second busy timeout. A busy or locked database returns HTTP `503` with code `unavailable`. Retry with the same IDs.
   - The background adaptive monitor (`adaptive.py`) wakes every `300s`, claims a 1-hour database lease (`adaptive_state.lease`), performs all candidate feature extraction, bootstrap ablations, and multi-pass VW fitting on a **non-blocking read transaction (`BEGIN`)**, and only acquires a sub-millisecond `BEGIN IMMEDIATE` lock at the end to verify that the lease, app erasure generation, max policy revision, active VW parent, and active logistic version are all unchanged before committing.

### Catalog Graphs and Recommendation Paths

*(See [Research Foundation §3.7](research.md#37-multi-hop-relational-graph-retrieval-acl-rppr--bridge-provenance) for the formal `ACL-RPPR` equations, memory bounds, and `100k–1M` scaling measurements.)*

Each graph space has a compressed sparse row index. A published document joins the space through an inline declaration or any live incident edge. Unpublished IDs can bridge paths and seed requests. A withdrawal masks both directions of every incident edge. During incremental refresh, the index redirects promoted IDs to their new document rows, replaces changed pairs and updates weighted degrees. Parallel relations and reverse contributions sum into one weight per ordered pair.

The graph walk reads the shared snapshot and keeps request-local arrays of reached vertices. It normalizes positive and negative references separately. At each of up to six hops, a vertex pushes when its residual divided by weighted out-degree reaches `0.00015`. It sends 70% of its mass proportionally to neighbors. Every arrival contributes 30% to the score, including arrivals at halted hubs and the final hop. A seed receives a score only when a path reaches it.

Each sign has a separate budget of 16,384 physical edge expansions across all hops. Parallel relations to the same neighbor count once per expansion. If a frontier exceeds the remaining budget, the walk skips neighborhoods that cannot fit. It admits the rest in decreasing order of residual divided by the larger of weighted out-degree and neighbor count, breaking ties by ascending vertex ID. Each admitted vertex sends to all its neighbors. A 100,000-edge star of weight 0.001 therefore stops before allocating its neighbor arrays. A temporary query anchor injects its supplied first-hop targets separately.

For more than 1,024 participating documents the graph signal stores values and bridges only for eligible positions reached by either sign. Full coverage takes a single count. Partial coverage keeps the sorted member positions. Unreached members remain comparable during fusion, evidence logging and per-channel selection. The audit's `retrieval.scored` reports all comparable graph documents. The final fused scores and random ordering still scale with the eligible catalog.

Retrieval divides each accumulated score by positive weighted in-degree raised to `0.35`. The 75th percentile of reached eligible positive scores sets the saturation scale, with negative scores as the fallback. Unreached participants count as measured zeros in fusion. Absent spaces contribute no weight. For clustering and diversity, each document uses a normalized sparse center containing itself and up to 64 neighbors.

Edge-only refreshes retain the existing dense partition. They can also reuse the public feed inventory when every public row has a host-supplied cluster. In a hybrid catalog, edits to the indexed dense population can change the deterministic centroid training sample and proposal set. The next reader rebuilds the partition in that case to keep hybrid draws consistent with a cold reload.

Positive paths carry the strongest bridge ID, breaking equal deliveries by lexical ID. Direct seed IDs are the fallback. The candidate audit and returned item can include `via_document_id` from the highest weighted positive graph signal with an explanation. Dense-first shadow measurements remain in the audit. Actor events and profile erasure leave catalog edges and generations unchanged.

---

## 5. Embedded In-Process Python API

In addition to running `tiny-rec serve` over HTTP, trusted Python 3.11–3.14 applications (such as the [`simulations/`](../simulations/app.py) host) can embed Tiny Rec directly in-process and share SQLite transactions between host tables and the recommendation ledger:

```python
import time
from contextlib import closing
from pathlib import Path
from tiny_rec import Engine, Failure, create_app
from tiny_rec import engine, store

db_path = Path(".tiny-rec/embedded.sqlite")
store.initialize(db_path)
core = Engine()

with closing(store.connect(db_path)) as db, db:
    db.execute("BEGIN IMMEDIATE")
    engine.write_policy(
        db,
        "my-app",
        "home",
        {
            "revision": 1,
            "actions": {"save": {"kind": "state", "key": "saved", "weight": 1.0}},
            "objective": {"action": "save", "window_seconds": 86400},
        },
    )
    core.document(
        db,
        "my-app",
        "article-1",
        1,
        {
            "visibility": "public",
            "metadata": {"cluster": "gardening"},
            "parts": [{"name": "title", "space_id": "topics-v1", "vector": [1.0, 0.0, 0.0]}],
        },
        now=time.time(),
    )
    feed_res = core.recommend(
        db,
        "my-app",
        {
            "request_id": "req-001",
            "actor": {"kind": "user", "id": "ada"},
            "surface": "home",
            "limit": 5,
            "eligibility": {"mode": "public"},
        },
        now=time.time(),
    )
```

Use `core.edges(db, "my-app", body)` with the same [edge batch](api.md#3-catalog-relationships-post-v1edges) as HTTP inside the caller’s write transaction. It returns `space_id`, `applied` and `unchanged`. A batch containing any stale or conflicting edge revision fails before writing any rows.

`Engine.delete_profile` and the module function `engine.delete_profile` use the caller's write transaction. Both take the same actor mapping as a recommendation and return `{"deleted": True}` if they removed any rows, otherwise `{"deleted": False}`.

```python
with closing(store.connect(db_path)) as db, db:
    db.execute("BEGIN IMMEDIATE")
    result = core.delete_profile(db, "my-app", {"kind": "user", "id": "ada"})
```

The engine uses `decisions_actor` and `imp_request` to remove impressions before deleting decisions. It then removes events, states, evidence, occurrences and the profile. Trial and model versions supply the keys for indexed lookups in `adaptive_actors` and `personal_readers`. Removing enrollments and decisions together keeps trial assignments consistent. The engine caches no actor history between requests.

For ASGI testing or custom FastAPI mounting, `tiny_rec.create_app(db_path, credentials, clock=None, *, max_body_bytes=16_777_216, vector_dtype="float16", ivf_min_docs=150_000)` returns a configured `FastAPI` application with an injectable clock, a request body size limit, and the same catalog precision and `SphericalIVF` indexing options as `Engine`.

---

## 6. Horizontal & Multi-Core Scaling Architecture

Tiny Rec scales along **three orthogonal axes** without introducing external cache clusters, message brokers, or distributed consensus protocols:

```mermaid
flowchart LR
    subgraph AppTier["Trusted Application Backend / L7 Router"]
        R["Stateless L7 Router\n(NGINX / Envoy / App Proxy)\nHash by Bearer Token / Tenant / Cohort"]
    end

    subgraph Shard1["Shard Node 1 (tiny-rec serve + SQLite WAL #1)"]
        W1A["Worker Thread 1\n(TLS VW + Tiled BLAS)"]
        W1B["Worker Thread N\n(TLS VW + Tiled BLAS)"]
        CAT1["Shared Immutable Columnar Catalog\n(fp16 + inv_norm + SphericalIVF + Graph CSR + Delta)"]
        DB1[("shard-1.sqlite\n(Apps A..K)")]
        W1A & W1B --> CAT1
        W1A & W1B -->|"<0.5ms Optimistic\nBEGIN IMMEDIATE"| DB1
    end

    subgraph ShardM["Shard Node M (tiny-rec serve + SQLite WAL #M)"]
        WMA["Worker Thread 1\n(TLS VW + Tiled BLAS)"]
        WMB["Worker Thread N\n(TLS VW + Tiled BLAS)"]
        CATM["Shared Immutable Columnar Catalog\n(fp16 + inv_norm + SphericalIVF + Graph CSR + Delta)"]
        DBM[("shard-M.sqlite\n(Apps L..Z)")]
        WMA & WMB --> CATM
        WMA & WMB -->|"<0.5ms Optimistic\nBEGIN IMMEDIATE"| DBM
    end

    R -->|"Tenant / Cohort A..K"| Shard1
    R -->|"Tenant / Cohort L..Z"| ShardM
```

1. **Axis 1 — Intra-Node Multi-Core Horizontal Concurrency (`recommend_concurrent`)**:
   - **Lock-Free Read Snapshots**: `POST /v1/recommend` reads policy, profile state, and watermarks under a non-blocking SQLite `WAL` snapshot (`BEGIN`), releases the database transaction immediately, and executes all vector scoring, clustering, shortlisting, Vowpal Wabbit inference (`_get_thread_workspace` per-thread LRU), and JSON serialization concurrently across Starlette worker threads (`10×` single-node QPS gain at `100k` items).
   - **Zero-Lock Idempotent Replays**: Matching 24-hour `request_id` retries and `409`/`503` pre-checks exit directly from the read snapshot without acquiring a write lock.
   - **Serializable `< 0.5 ms` Optimistic Commits**: Only the final batch `INSERT` (`impressions` + `decisions` + deferred `feed_inventories` / `adaptive_actors`) acquires `BEGIN IMMEDIATE`, re-verifying the snapshot watermarks in a single indexed SQL query (`_watermarks`) and re-drawing once under the writer lock if a concurrent mutation raced mid-flight.
2. **Axis 2 — Shared-Nothing Multi-Node & Multi-Shard Horizontal Scaling**:
   - **Strict `app`-Namespace Partitioning**: Each of the 29 tables includes an `app` column. Profile deletion targets one app and one qualified actor across all surfaces.
   - **Linear Fleet Scale-Out ($M \times$ QPS & $M \times 10^6$ Items)**: Multi-tenant SaaS platforms, regional storefronts, or user-cohort-partitioned applications run $M$ independent `tiny-rec serve` instances (across multiple CPU sockets/containers on one host or across $M$ hosts, each backed by its own SQLite `WAL` file) behind a stateless L7 router hashing by `Authorization` bearer token or tenant ID. Write throughput, RAM capacity, and catalog volume scale linearly ($O(M)$) with zero inter-node network chatter.
   - **Zero-Downtime Live Shard Rebalancing**: Individual `app` shards or single-tenant SQLite files migrate across nodes online via `sqlite3 .backup`, brief write drain / atomic L7 route switch, and `tiny-rec prune` cleanup.
3. **Axis 3 — Two-Stage Upstream Sharded Retrieval (`eligibility.mode: "allowlist"`)**:
   - When a single shared catalog exceeds one shard's $10^6$-item in-memory sweet spot ($10^7\text{--}10^9$ items), an upstream sharded ANN or lexical search cluster retrieves a coarse candidate pool (`10^3–10^4` IDs) and passes it via `eligibility: {"mode": "allowlist", "document_ids": [...]}`. Tiny Rec applies exact sub-millisecond `Base + Delta` vector lookups, multi-interest cone-calibrated reranking, reversible dislikes/undos, cluster diversity, exact propensities, and 14-day ITT bandit trials on the shortlist.
