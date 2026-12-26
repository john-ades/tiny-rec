# Operating Tiny Rec

Tiny Rec keeps its vector catalog, surface policies, user state, impression ledger, propensity audits, and trained model versions inside **one transactional SQLite database (`WAL` mode)**. Every operational CLI command targets that same `--db` path (default `.tiny-rec/service.sqlite`) and prints machine-readable JSON (`allow_nan=False`) to `stdout`.

This guide covers production deployment topologies, the complete 12-command `tiny-rec` CLI reference, autonomous dense-first VW learning and randomized trials, manual model governance, ledger pruning and audit compaction, online backups, and `0.1 → 1.0` migration.

---

## Deployment Topologies

### 1. Local / Bare-Metal Service (`uv` + `systemd`)

Tiny Rec runs on **Python 3.11** (prebuilt wheels for macOS, Linux `x86_64`/`aarch64`, and Windows `x64`) with zero network calls or GPU drivers. Bind `tiny-rec serve` to loopback (`127.0.0.1`) or a private VPC interface behind your application backend:

```sh
uv sync --locked --no-dev --python 3.11
mkdir -p /var/lib/tiny-rec
chmod 700 /var/lib/tiny-rec

# Store credentials outside web roots with strict 0600 permissions
(umask 077
cat > /var/lib/tiny-rec/credentials.json <<'JSON'
{
  "prod-app-rw":   {"app": "storefront", "scopes": ["catalog", "policy", "recommend", "events"]},
  "prod-webhooks": {"app": "storefront", "scopes": ["events", "outcomes"]}
}
JSON
)

uv run --locked --no-dev tiny-rec serve \
  --host 127.0.0.1 \
  --port 8000 \
  --db /var/lib/tiny-rec/service.sqlite \
  --credentials /var/lib/tiny-rec/credentials.json
```

> [!IMPORTANT]
> **Single-Process Uvicorn Topology**: Run a single `tiny-rec serve` process per SQLite file. Tiny Rec caches immutable catalog matrices in process memory (`Engine.cache`), executes storage transactions across Starlette's threadpool (`BEGIN IMMEDIATE` with a 30s `busy_timeout`), and coordinates off-path adaptive learning via database leases (`adaptive_state.lease`). Running multiple OS worker processes against one SQLite file duplicates the in-memory vector matrix without improving SQLite single-writer throughput.

### 2. Container Deployment (`Dockerfile`)

The repository [`Dockerfile`](../Dockerfile) builds a minimal `python:3.11-slim` image running as non-root user `tinyrec` with `/data` mounted as a persistent volume:

```sh
docker build -t tiny-rec:1.0.0 .

docker run -d --name tiny-rec \
  -p 127.0.0.1:8000:8000 \
  -v tiny-rec-data:/data \
  -e TINY_REC_CREDENTIALS='{"prod-token":{"app":"storefront","scopes":["catalog","policy","recommend","events"]}}' \
  tiny-rec:1.0.0
```

Run operator CLI subcommands against the mounted `/data/service.sqlite` directly inside the container:

```sh
docker exec tiny-rec tiny-rec learning-status \
  --db /data/service.sqlite --app storefront --surface home --revision 1
```

---

## Complete CLI Reference (`tiny-rec`)

Check the installed CLI version and subcommands at any time with `tiny-rec --version` (`tiny-rec 1.0.0`) and `tiny-rec --help`. Timestamp arguments (`--start`, `--end`, `--as-of`) accept either Unix epoch seconds (e.g., `1700000000.5`) or ISO 8601 timestamps **with an explicit timezone** (e.g., `2026-12-25T16:00:00Z`).

```sh
DB=.tiny-rec/quickstart.sqlite
rec() { uv run --locked --no-dev tiny-rec "$@"; }
```

| Subcommand | Required & Optional Flags | Operational Purpose |
| --- | --- | --- |
| `serve` | `[--db PATH] [--credentials FILE] [--host 127.0.0.1] [--port 8000]` | Start the `/v1` FastAPI HTTP server and 5-minute background adaptive monitor. Reads `TINY_REC_CREDENTIALS` if `--credentials` is omitted. |
| `inspect` | `--app APP --surface SURF --revision REV [--db PATH] (--request-id ID \| --actor KIND:ID --document DOC --visit VISIT) [--version N] [--as-of TS]` | Inspect a stored recommendation decision (`response`, `audit`, `vw_version`) or replay a 10-second implicit visit snapshot against active/frozen logistic scorer `version` (`0` = fixed rules). |
| `coverage` | `--app APP --surface SURF --start TS --end TS [--all-channels-revision REV] [--db PATH]` | Attest complete surface display + target telemetry over a closed historical interval (`end >= start`, not in the future). Add `--all-channels-revision REV` when **all app channels including organic activity** were completely captured. |
| `learning-status` | `--app APP --surface SURF --revision REV [--db PATH]` | Report active VW version, serving mode (`dense_first`, `signals`, `personal`, `ccb`), freeze flag, minimum sample gates, latest screening report, and trial enrollment/results. |
| `freeze` | `--app APP --surface SURF --revision REV [--db PATH]` | Pause autonomous VW fitting on this policy revision and cancel any currently running trial (`reason: "operator"`). |
| `resume` | `--app APP --surface SURF --revision REV [--db PATH]` | Unfreeze autonomous VW learning (fails if a manually promoted VW model is currently active; roll back manual VW first). |
| `train` | `--app APP --surface SURF --revision REV [--model logistic\|vw] [--vw-mode ccb\|signals\|personal] [--as-of TS] [--db PATH]` | Fit a candidate `logistic` visit scorer or `vw` ranker on matured, covered feedback up to `--as-of` (default: now). Creates a new version without activating it. |
| `versions` | `--app APP --surface SURF --revision REV [--model logistic\|vw] [--db PATH]` | List all trained versions, training diagnostics, and the currently `active` version (`0` = untrained content/fixed rule). |
| `promote` | `--app APP --surface SURF --revision REV --version N [--model logistic\|vw] [--db PATH]` | Activate candidate `version` `N` for live serving. Verifies the active incumbent has not changed since `N` was trained. Promoting `vw` freezes automation. |
| `rollback` | `--app APP --surface SURF --revision REV [--model logistic\|vw] [--db PATH]` | Revert active model to its recorded `parent_version` / `incumbent` (`0` returns to fixed rules / content prior). Rolling back `vw` freezes automation. |
| `prune` | `[--db PATH] [--retention-days 30] [--app APP] [--as-of TS] [--compact-audits] [--vacuum] [--dry-run]` | Delete matured decisions, impressions, and orphaned `feed_inventories` older than `--retention-days` ($\ge 1.0$), optionally `zlib`-compressing retained $>24\text{h}$ audits and running `VACUUM`. |
| `claim-legacy` | `--app APP --space-id SPACE [--db PATH]` | One-time offline `0.1 → 1.0` migration assigning a verified host `space_id` to unidentified 384-d legacy blobs in `app`. |

---

## Inspect a decision or a visit

### 1. Decision Audit Inspection (`--request-id`)

Set `REQUEST_ID` to any `request_id` previously served by `/v1/recommend`:

```sh
rec inspect --db "$DB" --app demo --surface first-feed --revision 1 --request-id "$REQUEST_ID"
```

The JSON output contains three top-level keys:
- **`response`**: Exact public HTTP response (`decision_id`, `policy_revision`, `profile_revision`, `items` with `impression_token`s).
- **`vw_version`**: Integer VW model version used (`0` when using the content prior).
- **`audit`**: Private decision ledger (automatically decompressed if compacted by `prune --compact-audits`), including:
  - `feed`: Resolved `strategy` (`dense`, `weighted`, `blend`, `fallback`, `cold`), `inventory` digest, `eligible_count`, `eligible_clusters`, `history_size`, `interest_weights`, `options`, and any `experiment` or `trial` arm assignment.
  - `retrieval`: Per-space `scored` document counts, `reference_count`, `rerank_pool`, and (when an adaptive model expands retrieval) `merged_pool` and `retrieved_by_model`.
  - `candidates`: Shortlisted pool ($\le \max(64, \text{limit})$) with `prior`, per-space `signals` (`kind`, `raw`, `similarity`, `positive`, `negative`), post-selection `shadow_signals`, `cluster`, `exposures`, `interests`, `unexpected`, and `objective_probability` (when scored by a signal predictor).
  - `slots`: Ordered selection trace recording `action_index`, conditional `probability`, `entropy_bits`, slot `intent` (`interest`, `discovery`, `rank`, `control`), hex `support` bitmask, and pairwise cosine similarities (`max_similarity`, `adjacent_similarity`).
  - `timing_ms`: Internal engine durations (`prepare`, `rank`, `before_decision_write`).

### 2. Implicit Visit Inspection (`--actor --document --visit`)

When a policy defines `observation` actions (such as `open`, `scroll`, or `dwell_s`) alongside an `objective`, Tiny Rec materializes a leak-free **10-second visit snapshot (`visit-at-10s-v1`)** anchored at the first received observation for a `visit_id` (or unambiguous `impression_token`):

```sh
rec inspect --db "$DB" --app demo --surface first-feed --revision 1 \
  --actor "user:reader-7" --document "$DOC" --visit "$VISIT" --version 0
```

Only observations both **occurring and received** within `[anchor.occurred, anchor.occurred + 10s]` enter the snapshot (`doc_log_length`, `distinct_actions`, `obs:<action>:value`, `obs:<action>:seen`, and configured `context:<key>` strings). Passing `--version N` replays the visit against logistic scorer version `N`, showing predicted `probability`, training `base_rate`, `intercept`, per-feature `log_odds_terms`, and resulting signed preference `contribution`. A `null` output indicates no snapshot had matured by `--as-of`.

---

## Automatic dense-first learning

New unweighted surfaces (`dense_first: true`, no `space_weights`, no host `experiment`) with a nonzero `objective` start serving immediately using the **anisotropy-calibrated dense prior** while registering an autonomous learning loop (`adaptive_state`). Signed feedback (`save`, `dislike`, `undo`) updates each reader's next request immediately, while in the background Tiny Rec tests whether combining non-dense spaces or learned Vowpal Wabbit signal weights improves user outcomes.

> [!NOTE]
> **Opting Out**: Set `"feed": {"adaptive": false}` in your policy if you want fixed dense-first serving without shadow logging or trials. Small applications that never reach the validation or trial sample floors simply remain safely on the dense prior indefinitely.

Check live automation progress at any time:

```sh
rec learning-status --db "$DB" --app demo --surface first-feed --revision 1
```

```mermaid
stateDiagram-v2
    [*] --> Collecting: New unweighted surface\nwith nonzero objective
    Collecting --> Screening: Hourly check &\n+20 eligible decisions\n(>=120 total)
    Screening --> Collecting: Gates or ablations\nnot met (kept_incumbent)
    Screening --> RunningTrial: Challenger beats incumbent,\ndense, base rate & shuffled\n(95% actor bootstrap CI > 0)
    RunningTrial --> HorizonWait: 14 days elapsed\n(enrollment closes)
    HorizonWait --> Evaluating: + objective.window_seconds\n(all outcomes matured)
    Evaluating --> Promoted: All-channel coverage, >=30/arm,\nSRM p >= 0.001, Welch 95% CI > 0,\np95 / fill / neg-rate guards pass
    Evaluating --> Rejected: No statistically significant\nlift or guardrail breach
    Evaluating --> Inconclusive: Missing all-channel coverage\nor <30 actors/arm
    Promoted --> Collecting: Challenger becomes\nnew active incumbent
    Rejected --> Collecting: Retain incumbent
    Inconclusive --> Collecting: Retain incumbent
    RunningTrial --> Frozen: Operator freeze, manual\npromote/rollback, policy rev,\nor scoring error recovery
```

### Supply complete observation windows

Tiny Rec **never assumes server uptime implies telemetry completeness**. An undisplayed card, an open attribution window, or an unattested time gap never generates a synthetic negative label. After verifying that your event pipeline delivered all `$visible` impressions, token-linked actions, and reversals for a closed historical interval `[START, END]`, attest coverage:

```sh
# 1. Surface telemetry coverage (enables offline training and signal screening)
rec coverage --db "$DB" --app demo --surface first-feed \
  --start "$START" --end "$END"

# 2. All-channel app coverage (REQUIRED to conclude an A/B experiment or adaptive trial)
rec coverage --db "$DB" --app demo --surface first-feed \
  --start "$START" --end "$END" --all-channels-revision 1
```

Adjacent or overlapping intervals merge automatically. Leave unattested gaps around client outages or logging interruptions. Only attest `--all-channels-revision` when **every channel in your application** — including organic search, direct navigation, and non-feed actions — was reliably recorded for both treatment and control readers.

### How a candidate earns traffic

1. **Off-Path Polling & Leases**: The FastAPI lifespan monitor polls every **5 minutes** (`300s`), attempting a fit at most **hourly** (`3600s`) per `(app, surface, policy_revision)` once at least **20 additional** eligible dense decisions have matured since `last_fit` (minimum **120** total decisions). Fitting runs on a read snapshot under a 1-hour database lease so `/v1/recommend` latency is unaffected.
2. **Leak-Free Temporal Split**: Validation takes the latest `max(100, len(history) // 4)` decisions (splitting strictly on whole timestamps via `np.nextafter` and advancing past `last_fit`). Training reconstructs labels **as known at the split timestamp** (`records(db, scope, cut)`), keeping at most the latest **20 decisions per actor** and requiring $\ge 20$ decisions, $\ge 10$ actors, $\ge 5$ positive actions, and $\ge 5$ non-actions. Validation requires $\ge 100$ decisions, $\ge 20$ actors, $\ge 10$ actions, and $\ge 10$ non-actions.
3. **Leave-One-Space-Out Signal Admission**: After serving each dense decision, Tiny Rec privately scores non-dense spaces (`shadow_signals`) on up to 64 returned slots. During screening, up to **8 extra spaces** (ordered by training support) are tested: an extra space is admitted **only** if it appears on $\ge 10$ validation cards and removing it worsens log loss with a strictly positive 95% paired actor-bootstrap lower bound (`500` actor resamples).
4. **Multi-Baseline Predictive Screening**:
   - The candidate must beat the active **incumbent** on the 95% paired actor-bootstrap interval (`ci95[0] > 0`), achieve positive mean log-loss reduction over the **calibrated dense prior**, **training base rate**, and a **shuffled-label control**, increase Brier score by at most `0.01`, and regress neither `new` nor `returning` reader cohorts ($\ge 10$ examples) by more than `0.01` log loss.
   - A `personal` challenger (reader-by-space terms) is attempted only when an automatic model is already active and $\ge 20$ returning readers ($\ge 10$ prior training decisions each) meet the validation floor; it must additionally beat a **freshly fitted shared predictor** on those same returning readers by 95% actor bootstrap. During serving, new and unqualified actors automatically fall back to `shared_version`.
   - When active, each admitted extra space can propose up to `max(1, budget // 4)` additional candidates (`16` for a `64`-item shortlist, using pooled matrix centers in `cascade` mode to propose multivector items for MaxSim) before VW reranks the merged union inside existing diversity and discovery constraints.
5. **14-Day 10% Randomized Canary Trial**: Passing challengers enter a **14-day (`1,209,600s`)** enrollment window routing **10%** of eligible actors to the challenger and **90%** to the incumbent via deterministic SHA-256 hash. After day 14, enrollment closes and the worker waits one full `objective.window_seconds` horizon so every enrolled actor's fixed outcome window matures.
6. **Intention-to-Treat Promotion & Operational Guardrails**: Full promotion requires:
   - Complete `experiment_coverage` (`--all-channels-revision`) spanning `[enrolled, enrolled + horizon]` for **every** enrolled actor (counting retained acquisitions across all app channels, including assigned readers who viewed zero cards).
   - Unchanged active incumbent VW and logistic versions throughout the trial.
   - At least **30 actors per arm** and an exact binomial **Sample Ratio Mismatch (SRM)** p-value $\ge 0.001$.
   - A favorable two-sided **95% Welch's $t$-interval** strictly excluding zero.
   - **Latency Guardrail**: Challenger internal p95 (`timing_ms.before_decision_write`) $\le \max(38.0\text{ ms},\; 1.25 \times \text{p95}_{\text{incumbent}} + 1.0\text{ ms})$.
   - **Experience Guardrails**: Mean attainable slate fill drops by at most **1 percentage point** (`-0.01`), and the fraction of actors recording negative-weight actions rises by at most **1 percentage point** (`+0.01`).

### Freeze, resume and rollback

Operators retain unconditional override authority over autonomous learning:

```sh
# Pause background fitting and cancel any running 14-day trial
rec freeze --db "$DB" --app demo --surface first-feed --revision 1

# Resume background learning (requires no manually promoted VW model to be active)
rec resume --db "$DB" --app demo --surface first-feed --revision 1

# Revert to parent VW version and freeze automation
rec rollback --db "$DB" --app demo --surface first-feed --revision 1 --model vw
```

- Publishing a new policy `revision` automatically freezes the superseded policy revision (`reason: "policy_changed"`).
- Manually running `promote` or `rollback` on `--model vw` freezes automation so background jobs never overwrite an operator's explicit choice. Note that an automatic trial candidate **cannot** be manually promoted unless its randomized trial status is `"promoted"`.
- **Automatic Scoring Fault Recovery**: If a VW workspace ever raises an exception during `/v1/recommend`, `Engine.recommend` transparently re-runs the draw with the exact same deterministic seed on the content prior (`model_fallback: "scoring_error"`), freezes automation, cancels the challenger if the error occurred in the treatment arm, or rolls the active incumbent back one version to its parent.

---

## Train and activate a model

For manually governed surfaces (`feed.adaptive: false` or explicit `space_weights`), serving models change **only** when you explicitly run `promote` or `rollback`.

Tiny Rec supports two complementary manually managed learners per `(app, surface, policy_revision)`:

1. **`--model logistic` (10-Second Implicit Visit Scorer)**: Fits an L2-regularized `LogisticRegression` (capping each actor's total sample weight at the median actor visit volume) to predict the target `objective` from early 10-second `observation` features (`visit-at-10s-v1`). Requires $\ge 30$ mature covered visits across $\ge 8$ actors with $\ge 5$ positive and $\ge 5$ negative labels. When promoted, an observed visit's profile weight becomes `objective_weight * clip(2 * (p - base_rate), -1, 1)`.
2. **`--model vw` (Full-Slate Ranker / Signal Predictor)**: Trains a Vowpal Wabbit policy (`ccb`, `signals`, or `personal`) on mature, covered card displays ($\le 20$ latest decisions per actor; requires $\ge 20$ decisions across $\ge 10$ actors with $\ge 5$ positive and $\ge 5$ negative labels for `signals`/`personal`, or $\ge 2$ distinct non-null reward values for `ccb`).

```sh
# 1. Attest closed telemetry coverage
rec coverage --db "$DB" --app demo --surface first-feed --start "$START" --end "$END"

# 2. Fit a candidate version (does NOT alter live serving)
MODEL=logistic  # or: vw
rec train --db "$DB" --app demo --surface first-feed --revision 1 --model "$MODEL"
rec versions --db "$DB" --app demo --surface first-feed --revision 1 --model "$MODEL"

# 3. Validate offline (see docs/evaluation.md), then promote or roll back
rec promote --db "$DB" --app demo --surface first-feed --revision 1 --model "$MODEL" --version "$VERSION"
rec rollback --db "$DB" --app demo --surface first-feed --revision 1 --model "$MODEL"
```

> [!TIP]
> Manual `tiny-rec train` runs inside a `BEGIN IMMEDIATE` write transaction. On busy deployments, copy the database cleanly first (`sqlite3 service.sqlite ".backup '/tmp/snap.sqlite'"`) to evaluate with `python -m evals` and run `tiny-rec train` during a low-write window.

---

## Learn which signals predict an action

When your catalog carries multiple vector spaces — for example, dense text embeddings (`text-v1`), sparse keyword weights (`tfidf-v1`), and audio embeddings (`audio-v1`) — publish them under **distinct `space_id`s** rather than pre-blending them into one vector. Distinct spaces allow Vowpal Wabbit to learn which modality actually predicts your surface `objective`:

1. Deliver `$visible` events with each card's `impression_token`, link card-driven target actions to that token, and continue delivering organic actions and state corrections (`positive_weight_only: true` for multi-star rating keys).
2. Attest closed `coverage` windows where target events were reliably captured.
3. Run an out-of-time evaluation first using [`python -m evals signals`](evaluation.md#test-retrieval-signals) with `--train-end "$CUT" --as-of "$END"` before training a deployable candidate at `--as-of "$CUT"`:

```sh
uv run --locked --no-dev tiny-rec train \
  --db "$DB" --app "$APP" --surface "$SURFACE" --revision "$REV" \
  --as-of "$CUT" --model vw --vw-mode signals
```

| `--vw-mode` | Model Formulation & Serving Behavior |
| --- | --- |
| `ccb` *(default)* | **Conditional Contextual Bandit (`--ccb_explore_adf --epsilon 0.15 -b 16 -q sm -q sr`)**: Learns directly from logged slot actions, feasible slot hex masks, signed rewards, and conditional selection probabilities across `|s` (context), `|a` (prior), `|m` (short categorical metadata), and `|r` (per-space retrieval, exposure, and interest coverage features). Replaces the slot draw directly when promoted. |
| `signals` | **Shared Action Predictor (`--loss_function logistic --link logistic -b 20 -q sr`)**: Multi-pass L2-regularized predictor anchored on `prior`, per-space similarity and signed affinities, cross-space concordance (`min_sim`, `spread`, `min_net`, `cov`), and Linear-PAL training-time slot-position offsets (`|b`, evaluated at reference slot `0` at serve time). Orders feasible slot masks by `weight * (p - base_rate)` while preserving 15% plausible-mask exploration. |
| `personal` | **Reader-Specific Signal Predictor**: Adds hierarchical `PERSONAL_SCALE = 0.22` hashed actor-by-space terms (`|u`) on top of `signals`. Recommended only after verifying gains over shared `signals` on returning readers. |

---

## Prune and compact ledger history

Every `/v1/recommend` call persists a decision row, per-slot `impressions` rows, and (when a new eligible subset appears) a compressed `feed_inventories` snapshot (~17.8 KB per new-actor decision on a 10k catalog). On long-running services, run `tiny-rec prune` periodically (e.g., via daily cron or systemd timer):

```sh
# Preview deletions, compactions, and protected active-window counts without writing
rec prune --db "$DB" --retention-days 30 --compact-audits --dry-run

# Apply pruning and zlib-compress retained >24h decision audits
rec prune --db "$DB" --retention-days 30 --compact-audits

# Optional: during a brief maintenance window, checkpoint WAL and reclaim disk pages
rec prune --db "$DB" --retention-days 30 --compact-audits --vacuum
```

### Safety Invariants of `tiny-rec prune`

- **24-Hour Idempotency Floor**: `--retention-days` must be $\ge 1.0$ (`86,400s`); decisions younger than 24 hours are never deleted or compacted so exact `request_id` replays remain fast.
- **Automatic Window & Trial Protection**: Any decision still inside its policy revision's `objective.window_seconds`, `experiment.window_seconds`, or a currently `running` adaptive trial (`created >= trial.started`) is **automatically protected** (`protected_decisions` in output JSON), even if older than `--retention-days`.
- **Transparent Audit Compaction**: `--compact-audits` compresses retained `decisions.audit` JSON strings older than 24 hours into level-6 `zlib` BLOBs. `inspect`, `train`, background `adaptive` validation, and offline `evals` decompress BLOB and text audits seamlessly via `store.loads()`.
- **Orphaned Inventory Cleanup**: `feed_inventories` snapshots unreferenced by any surviving decision are garbage-collected automatically. (Note: `events`, `states`, `occurrences`, `documents`, and trained models are preserved.)

### Online Backups, Security & Privacy

- **Consistent WAL Backups**: Never copy a live `.sqlite` file with plain `cp` while `service.sqlite-wal` has active writers. Use SQLite's online backup API (`sqlite3 /data/service.sqlite ".backup '/backups/tiny-rec-$(date +%F).sqlite'"`), which copies consistent pages without blocking readers.
- **Sensitive Data Boundary**: Treat SQLite database files, WAL sidecars, and `tiny-rec inspect` / `evals report` outputs as **confidential user data** — they contain document IDs, user behavioral histories, and preference affinities. Hashed VW feature indices can collide and are not an anonymization mechanism.

---

## Upgrading from 0.1

Tiny Rec `1.0` (and `0.2`) preserves all five `/v1/*` HTTP paths and response payloads while moving text/media embedding generation into your host publisher (`create_app` no longer accepts an `encoder=` parameter).

1. **Back Up First**: Stop `0.1` writers and save a consistent backup of your SQLite file and `0.1` environment. Do not run `0.1` and `1.0` concurrently against the same database.
2. **Automatic Schema Upgrade & Legacy Isolation**: Opening a `0.1` database with `1.0` adds `documents.vector_layout`, `embedding_spaces`, and adaptive learning tables automatically. Existing 384-dimensional blobs remain readable inside the isolated reserved space `__tiny_rec_legacy_384__` (which matches legacy items against each other via seed IDs and historical feedback, and permits exact idempotent retries of already-committed `0.1` text payloads at their current revision, while rejecting new `"text"` revisions with `400 vectors_required`).
3. **Claim or Backfill Vector Spaces**:
   - If **every** unidentified item in an `app` was encoded with the exact same model and preprocessing (such as the original pinned Granite 97M configuration), assign its verified `space_id` offline in one atomic step without rewriting vector bytes or historical decisions:
     ```sh
     uv run --locked --no-dev tiny-rec claim-legacy \
       --db upgrade.sqlite \
       --app demo \
       --space-id 'ibm-granite/granite-embedding-97m-multilingual-r2@d0638e6c9b1f30388df3fd3187951b547c422883/cls-l2-512'
     ```
   - Otherwise (or when migrating encoders later), publish new vector representations at a higher document `revision` alongside existing spaces during backfill, switch `space_weights` in a new policy revision, and drop old parts on subsequent updates.
4. **Verify Before Resuming Traffic**: Check `tiny-rec versions` for both `logistic` and `vw`, verify a read-only `python -m evals report`, and publish a new policy revision when opting an existing surface into `adaptive: true` or new hybrid `space_weights`.
