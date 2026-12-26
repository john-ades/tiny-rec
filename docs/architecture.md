# System Architecture & Internals

This document details the internal architecture, module boundaries, dataflow, transactional SQLite schema, binary storage formats, caching invariants, and concurrency model of **Tiny Rec (`1.0.0`)**.

---

## 1. Architectural Overview

Tiny Rec is designed as a **stateful personalization and experimentation sidecar** (or embedded in-process engine) for trusted application backends. Rather than bundling heavy neural encoders or distributed coordination services (Redis, Kafka, external vector databases), Tiny Rec unifies the vector catalog, user preference state, impression ledger, propensity audit log, and model registry inside **one transactional SQLite database in Write-Ahead Logging (`WAL`) mode**.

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
        MAINT["Window-Safe Ledger GC\n(tiny_rec.maintenance)"]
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
| [`api.py`](../src/tiny_rec/api.py) | 227 | FastAPI server, bearer scope authentication, streaming payload-size enforcement (`16 MiB`), finite-JSON + Draft 2020-12 OpenAPI validation, threadpool execution, and `BEGIN IMMEDIATE` transaction wrapping with `503` lock backpressure. |
| [`openapi.yaml`](../src/tiny_rec/openapi.yaml) | 685 | Authoritative OpenAPI 3.1 contract loaded at runtime to validate every `/v1/*` request and served at `/openapi.json`. |
| [`cli.py`](../src/tiny_rec/cli.py) | 314 | `tiny-rec` command-line interface covering all 12 serving, inspection, coverage, learning, rollout, migration, and pruning subcommands. |
| [`store.py`](../src/tiny_rec/store.py) | 132 | SQLite connection factory (`WAL`, `foreign_keys=ON`, `busy_timeout=30000`, `synchronous=NORMAL`), canonical JSON serialization (`allow_nan=False`), transparent `zlib` audit decompression, SHA-256 digests, and idempotent schema initialization. |
| [`engine.py`](../src/tiny_rec/engine.py) | 843 | Document revisioning and tombstones, generation-cached catalogs, policy validation, two-timescale profile compression (`_compress_positives`), reversible event state machines (`_preference`, `_outcome`, `_observe`), idempotent recommendation replay, and hourly delivery counters. |
| [`vectors.py`](../src/tiny_rec/vectors.py) | 219 | App-scoped embedding space registry, overflow-safe float64-to-float32 L2 normalization, compact binary blob codec, legacy 384-d space isolation (`__tiny_rec_legacy_384__`), symmetric part centers, and tiled `128 × 512` ColBERT MaxSim. |
| [`retrieval.py`](../src/tiny_rec/retrieval.py) | 347 | Contiguous `DenseIndex` matrices, sparse inverted posting lists, 30th-percentile anisotropic cone calibration, temperature-gated ($\tau = 0.06$) multi-interest pooling, asymmetric negative attenuation, two-stage cascade shortlisting, and adaptive multi-space candidate expansion. |
| [`routing.py`](../src/tiny_rec/routing.py) | 75 | Surface strategy resolution (`dense`, `weighted`, `blend`, `fallback`, `cold`), automatic `adaptive_state` registration on new unweighted surfaces, and post-selection `shadow_signals` measurement on up to 64 selected slots. |
| [`feed.py`](../src/tiny_rec/feed.py) | 447 | `Settings` and `Selection` dataclasses, greedy cosine leader clustering (`spaces-cosine-v2`), compressed `feed_inventories` persistence, deterministic experiment hashing, candidate metadata/novelty annotation, plausible-rival slot masks (`_plausible_mask`), and pairwise slate similarity tracking. |
| [`ranking.py`](../src/tiny_rec/ranking.py) | 561 | Shortlist construction (per-interest representatives, discovery reservations, cluster leaders), sequential slot drawing (`_epsilon_draw`, VW `--ccb_explore_adf`, or VW signal utility), MMR discovery penalties, thread-safe cached VW `Workspace` execution, and multi-pass L2-regularized CCB training. |
| [`signals.py`](../src/tiny_rec/signals.py) | 203 | Supervised VW logistic action prediction (`signals` and `personal` modes), residual `prior` anchoring, cross-space concordance features, hierarchical `PERSONAL_SCALE = 0.22` reader crosses, and Linear-PAL `|b` display-position debiasing (`serializer = 2`). |
| [`learning.py`](../src/tiny_rec/learning.py) | 602 | Leak-free 10-second `as-of` visit feature snapshots (`visit-at-10s-v1`), unified cross-surface objective acquisition resolution (`objective_facts`, `acquisitions`), merged telemetry coverage intervals, and median-actor-weighted scikit-learn L2 Logistic Regression. |
| [`bandit.py`](../src/tiny_rec/bandit.py) | 233 | Closed-window impression-to-outcome attribution (`_rewards`) and versioned VW model training, listing, promotion, and parent rollback. |
| [`validation.py`](../src/tiny_rec/validation.py) | 233 | Strict temporal cutoff splitting (`np.nextafter`), as-of label reconstruction, leave-one-space-out ablation screening, actor-cluster bootstrap gates, cohort non-regression checks, and freshly-fitted shared baseline screening for personal challengers. |
| [`adaptive.py`](../src/tiny_rec/adaptive.py) | 192 | FastAPI lifespan background monitor (5-minute poll, 1-hour surface cooldown, 1-hour single-writer lease), snapshot training off the HTTP path, and optimistic concurrency verification before publishing trials or promotions. |
| [`rollout.py`](../src/tiny_rec/rollout.py) | 188 | Serving-time trial enrollment (14-day window, 10% deterministic treatment hash), personal-to-shared reader fallback, operator `freeze`/`status`, and automatic one-step `recover` fallback on model scoring exceptions. |
| [`trial.py`](../src/tiny_rec/trial.py) | 128 | Post-trial Intention-to-Treat (ITT) all-channel outcome aggregation and operational guardrails (`p95_ms`, `fill`, `negative_rate`, arm consistency). |
| [`comparison.py`](../src/tiny_rec/comparison.py) | 71 | Shared statistical primitives: exact binomial Sample Ratio Mismatch (`srm_p`), two-sided Welch's $t$-test 95% CI, 80%-power Minimum Detectable Effect (`mde80`), equivalence margins, and 500-draw paired actor-cluster bootstrap intervals. |
| [`maintenance.py`](../src/tiny_rec/maintenance.py) | 160 | Retention-safe pruning of matured `decisions`, `impressions`, and unreferenced `feed_inventories`, `zlib` compaction of >24h decision audits, and optional WAL truncation + `VACUUM`. |

---

## 2. Request & Event Dataflow

### 2.1 Recommendation Request Lifecycle (`POST /v1/recommend`)

Every recommendation request executes inside an atomic transaction (`BEGIN IMMEDIATE` via HTTP, or caller-managed transaction via `Engine.recommend`) while reading pre-built, immutable numpy arrays from the in-memory `Catalog` generation cache.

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
    API->>DB: BEGIN IMMEDIATE
    API->>Eng: core.recommend(db, app, body, now)
    Eng->>DB: Fetch latest policy & check request_id idempotency
    alt Matching retry within 24h & items still eligible at pinned revisions
        Eng-->>Host: Replay exact stored RecommendResponse
    else Conflicting payload or superseded items
        Eng-->>Host: HTTP 409 idempotency_conflict / decision_superseded
    end
    Eng->>DB: Verify profile_revision >= min_profile_revision (else 503)
    Eng->>Eng: Load/refresh generation-keyed Catalog & Indexes
    Eng->>DB: Reconstruct signed profile weights & active hides
    Eng->>Eng: Intersect eligibility (public | allowlist) \ hidden
    Eng->>Eng: Compress >6 positive weights into 6 recent + <=10 decayed medoids
    Eng->>Ret: Resolve strategy (dense / weighted / blend / fallback / cold)
    Eng->>Rank: Load/create zlib-compressed feed_inventories cluster map
    Eng->>DB: Resolve active VW version or enroll in running 10% adaptive trial
    Eng->>Rank: Build shortlist (<= max(64, limit)) & draw slots sequentially
    opt Adaptive dense-first surface (unfrozen)
        Eng->>Ret: Compute post-draw shadow_signals on <=64 returned slots
    end
    Eng->>DB: Mint impression_tokens -> INSERT impressions & decisions
    API->>DB: COMMIT
    Eng-->>Host: 200 OK {decision_id, policy_revision, profile_revision, items}
```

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

`store.initialize(path)` creates 23 tables inside a single SQLite file configured with `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=30000`, and `PRAGMA synchronous=NORMAL`.

### 3.1 Catalog, Vector Spaces & Policies

| Table | Primary Key | Purpose & Key Columns |
| --- | --- | --- |
| `documents` | `(app, id)` | Live documents and tombstones. Stores `revision`, SHA-256 `fingerprint` of the unnormalized write body, JSON `body` (`visibility`, `metadata`; `NULL` when withdrawn), binary `vectors` BLOB, `vector_layout` JSON descriptor, and legacy `length`. |
| `published` | `(app, id)` | Immutable first-publication Unix timestamp (`created`), written via `INSERT OR IGNORE` only when a non-tombstone document body first arrives. Survives subsequent revisions and pre-arrival tombstones. |
| `embedding_spaces` | `(app, space)` | Permanent per-app space registry locking `kind` (`dense`, `sparse`, `multivector`) and `width` (`0` for `sparse`, column dimension $D \ge 1$ otherwise). |
| `catalogs` | `(app)` | Monotonically incrementing integer `generation`, bumped on every document write, withdrawal, or `claim-legacy` operation to invalidate in-memory `Engine.cache` snapshots. |
| `policies` | `(app, surface, revision)` | Immutable canonical JSON `body` of every published surface policy revision. |
| `dense_defaults` | `(app, surface)` | Marker table recording surfaces created on `>= 0.2` so omitted `feed.dense_first` defaults to `True` while preserving pre-upgrade `blend` behavior on migrated surfaces. |
| `feed_inventories` | `(id)` | `zlib`-compressed JSON array of `[doc_id, revision, cluster_group, published_ts]` keyed by `SHA-256([app, generation, space_weights, "spaces-cosine-v2", similarity, cluster_field, eligible_ids_digest])`. |

### 3.2 Binary Vector Encoding (`documents.vectors` & `vector_layout`)

To avoid JSON parsing overhead on catalog loads and cut per-document storage by ~78% (`9,630 → 2,121` bytes for 384-d items), `vectors.encode` packs all parts of a document into a single contiguous little-endian binary `BLOB` accompanied by a compact JSON `vector_layout` tuple list `[[space_id, kind, width, lengths], ...]`:

- **Dense (`kind = "dense"`)**: Each part is L2-normalized in `float64` (pre-scaled by `max(abs(x))` to prevent underflow/overflow) and stored as `width` contiguous `<f4` (32-bit IEEE float, 4 bytes/coord) values (`length = 1`).
- **Multivector (`kind = "multivector"`)**: Each part with $L$ rows is row-wise L2-normalized and stored as $L \times \text{width}$ contiguous `<f4` values (`length = L`).
- **Sparse (`kind = "sparse"`)**: Zero weights are stripped, remaining coordinates are sorted by index, validated in $[0, 2^{63}-1]$ and float32 range, and packed as $L$ `<i8` (64-bit signed integer, 8 bytes) term indices followed immediately by $L$ `<f4` (4 bytes) float32 weights (`12 * L` bytes per part).

### 3.3 Decisions, Impressions, Events & Profile State

| Table | Primary Key | Indexes & Operational Role |
| --- | --- | --- |
| `profiles` | `(app, actor)` | Monotonic integer `revision` watermark incremented whenever an ingested event mutates `evidence`, `states`, or `occurrences`. |
| `decisions` | `(app, request_id)` | Indexes: `decisions_scope(app, surface, policy_revision, created)`, `decisions_actor(app, actor, surface)`. Stores request `fingerprint`, canonical `response` JSON, `audit` (UTF-8 JSON text for `<24h` decisions; `zlib`-compressed `BLOB` after `prune --compact-audits`), and active `vw_version`. |
| `impressions` | `(token)` | Index: `imp_request(app, request_id)`. Maps 192-bit URL-safe `impression_token` to `(app, request_id, actor, surface, policy_revision, document_id, context, doc_length)`. |
| `events` | `(app, event_id)` | Indexes: `events_token`, `events_scope`, `events_actor`, `idx_learning_events`. Immutable append-only event log recording both client `occurred` time and server `received` time, `effective` (`1` if `accepted`, `0` if `ignored`), payload `fingerprint`, and linked `token`. |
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
| `personal_readers` | `(app, surface, policy_revision, version, actor)` | Allowlist of returning actors ($\ge 10$ prior eligible decisions at training cutoff) qualified to use a `personal` VW model; unlisted/new actors fall back cleanly to `shared_version`. |

---

## 4. In-Memory Caching, Thread Safety & Concurrency

Tiny Rec achieves low-millisecond p95 latency (`~0.9–3.3 ms` warm dense across `1k–10k` items) without external caches through four carefully scoped in-memory structures:

1. **Generation-Keyed `Catalog` Snapshot (`Engine.cache`)**:
   - Protected by `Engine.lock` (`threading.RLock`), `Engine.catalog(db, app)` checks `SELECT generation FROM catalogs WHERE app=?` (a single primary-key lookup) on every request.
   - When `generation` is unchanged, all concurrent requests share the immutable `Catalog` dataclass containing pre-decoded `DenseIndex` contiguous float32 matrices (`matrix.flags.writeable = False`), sparse inverted lists, precomputed part centers, and `public_docs` / `public_digest`.
   - **Zero Cross-User Contamination Invariant**: Request-time actor history (`seen`, `interacted`, `interests`, `seeds`) is isolated strictly inside ephemeral `feed.Selection` objects and never mutates any dictionary or array in `Catalog`.
2. **Rollback-Verified Inventory Cluster Cache (`Engine.groups`)**:
   - Bounded 4-entry FIFO dictionary mapping inventory SHA-256 keys to `{doc_id: cluster_label}` maps.
   - Before trusting an in-memory hit, `feed.inventory()` executes `SELECT 1 FROM feed_inventories WHERE id=?` inside the current SQLite transaction so a rolled-back transaction can never leave phantom state in memory.
3. **Locked Vowpal Wabbit Workspace Cache (`ranking._serving_workspace`)**:
   - `@lru_cache(maxsize=4)` keyed by immutable `model: bytes` BLOBs avoids re-deserializing VW weights on every request.
   - Because native C++ `vowpalwabbit.Workspace` instances are stateful across `predict()` calls, all serving and validation predictions acquire `ranking._workspace_lock` (`threading.RLock`). An `atexit` hook clears the cache cleanly before Python interpreter shutdown.
4. **SQLite Concurrency & Off-Path Background Training**:
   - FastAPI executes synchronous storage handlers inside Starlette's threadpool (`run_in_threadpool`). Write transactions use `BEGIN IMMEDIATE` with a 30-second `busy_timeout`; if lock contention exceeds the timeout, `api.py` translates `sqlite3.OperationalError` (`locked`/`busy`) into HTTP `503 {"code": "unavailable"}` instructing callers to retry with preserved IDs.
   - The background adaptive monitor (`adaptive.py`) wakes every `300s`, claims a 1-hour database lease (`adaptive_state.lease`), performs all candidate feature extraction, bootstrap ablations, and multi-pass VW fitting on a **non-blocking read transaction (`BEGIN`)**, and only acquires a sub-millisecond `BEGIN IMMEDIATE` lock at the end to verify that the lease, max policy revision, active VW parent, and active logistic version are all unchanged before committing.

---

## 5. Embedded In-Process Python API

In addition to running `tiny-rec serve` over HTTP, trusted Python 3.11 applications (such as the [`simulations/`](../simulations/app.py) host) can embed Tiny Rec directly in-process and share SQLite transactions between host tables and the recommendation ledger:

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

For ASGI testing or custom FastAPI mounting, `tiny_rec.create_app(db_path, credentials, clock=None, max_body_bytes=16_777_216)` returns a fully configured `FastAPI` application instance supporting deterministic clock injection (`clock=lambda: now[0]`) and custom body size limits.
