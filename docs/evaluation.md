# Tiny Rec evaluation guide

Tiny Rec ships a comprehensive, read-only evaluation and benchmarking harness (`evals/`) organized around three distinct scientific questions:

1. **Slate Structure & Relevance Alignment**: Does each recommended slate cover distinct user interests, avoid redundant near-duplicates, and surface relevant candidates across dense, sparse, multivector, and relational graph spaces? *(Evaluated offline on exhaustively graded catalogs without user logs.)*
2. **Out-of-Time Predictive Calibration**: Do learned visit scorers and Vowpal Wabbit signal models accurately predict future user actions on unseen timestamps without position-bias distortion or actor overfitting? *(Evaluated on mature, coverage-attested display ledgers and chronological rating archives.)*
3. **Causal Incremental Lift**: Did recommendations **cause** more retained user outcomes than a simpler baseline or no feed at all? *(Established strictly via user-randomized Intention-to-Treat trials with complete all-channel outcome capture.)*

---

## Command Overview & Safety Invariants

Install the optional `eval` dependency group (`onnxruntime`, `tokenizers`, `huggingface-hub`, `matplotlib`, `psutil`, `httpx`, `packaging`) in a Python 3.11 checkout:

```sh
uv sync --locked --group eval --python 3.11
```

Every `python -m evals` subcommand enforces four reproducibility and safety invariants:
- **Zero Mutation of Serving Databases**: Database commands (`report`, `signals`, `train-cost`) open SQLite via read-only URI (`?mode=ro`) with `PRAGMA query_only=ON` (or benchmark an isolated temporary backup in `train-cost`). No evaluation command ever trains, promotes, or alters a serving model.
- **No Silent Overwrites**: `--output FILE.json` and `--plot FILE.png` open files exclusively (`"x"` mode) and fail if the destination already exists so prior experiment artifacts are never clobbered.
- **Null Honesty (`allow_nan=False`)**: Undefined denominators (e.g., Recall/NDCG when zero positives exist, or verified `unseen` when `history_complete` is `false`) remain `null` with explicit per-metric observation counts `{"mean": ..., "n": ...}` rather than silently imputing zeros.
- **Machine-Checked Regression Gates (`--gates`)**: Accepts a JSON map of dot-separated metric paths to inclusive `{"min": ..., "max": ...}` bounds. Missing/`null` values **never** pass a gate. Exit code `0` indicates all gates passed; `1` indicates failed gates or insufficient evidence; `2` indicates invalid CLI arguments.

| Command | Requires DB? | Primary Purpose |
| --- | :---: | --- |
| `cases` | No *(uses Granite)* | Cold-start single-space relevance, diversity, negative controls, and exploration-rate sweep ([`evals/cases.json`](../evals/cases.json)). |
| `hybrid` | No *(uses Granite)* | 208-document 3-space (`dense` + `terms` + `phrases` MaxSim) cascade recall, RRF, and CCB replay check ([`evals/hybrid.json`](../evals/hybrid.json)). |
| `graph` | No downloads | Checks multi-hop retrieval, bridge explanations, signed feedback and one-way social links on a synthetic catalog. |
| `adaptive` | No *(uses Granite)* | 48-case (`validation` / `test`) dense-first parity, signed multi-interest (`2 pos + 1 neg`), and exact-SKU benchmark ([`evals/adaptive.json`](../evals/adaptive.json)). |
| `report` | Yes *(read-only)* | Full snapshot & longitudinal audit of a recorded surface ledger (ranking, diversity, novelty, fatigue, Gini, trajectories, OPE, and A/B trials). |
| `signals` | Yes *(read-only)* | Out-of-time (`--train-end < --as-of`) VW `signals` / `personal` log-loss, calibration, and leave-one-space-out bootstrap ablation. |
| `ratings` | MovieLens ZIP | Chronological 60/20/20 global-timestamp evaluation on 100,836 MovieLens ratings (`stars >= 4`) with zero same-second leakage. |
| `bench` | No *(temp DB)* | In-process HTTP + SQLite latency (`p50`/`p95`/`p99`), multi-worker concurrency (`--workers`), `--fast-load` large-catalog IVF vs. exact profiler (`10k–1M` docs), disk growth, RSS, and package footprint. |
| `train-cost` | Yes *(temp backup)* | Measures wall/CPU training time, peak RSS, serialized model byte size, and promotion latency for `logistic` and `vw` on a private DB copy. |

---

## Start without user data

Run the cold-start case suite against the shipped 16-document, 8-profile fixture ([`evals/cases.json`](../evals/cases.json)) using the pinned IBM Granite 97M multilingual ONNX encoder ([`examples/granite_embeddings.py`](../examples/granite_embeddings.py)):

```sh
uv run --locked --group eval python -m evals cases \
  --gates evals/gates.json \
  --output cases-result.json \
  --plot cases-result.png
```

To test your own domain catalog before collecting live traffic, pass `--input custom-cases.json` containing `"limit"`, `"documents"` (`{id: text}`), at least two `"judgments"` (`[{"seed": text, "grades": {id: 0..30}}]`, where unlisted eligible IDs in authored fixtures are explicitly graded `0`), and an optional `"feed"` settings object.

`cases` compares seven selectors on identical grades and depth:
1. **`full`**: Complete Tiny Rec constrained selector (`diverse: true`, `prefer_unseen: true`, `exploration: 0.2`).
2. **`content`**: Deterministic greedy content prior (`control: "greedy"`).
3. **`unconstrained`**: Sampled selector bypassing cluster diversity and novelty masks (`control: "unconstrained"`).
4. **`tfidf`**: Lexical `TfidfVectorizer` cosine baseline.
5. **`nonpersonalized`**: Empty user profile control (`interests = {}`).
6. **`shuffled`**: Mismatched user profile control (cyclically rotated seed `(i + 1) % N`).
7. **`random`**: Uniform random eligible ordering (`control: "random"`).

Alongside these seven comparators, `exploration_sweep` holds seeds and judgments fixed while sweeping `feed.exploration` across `0.0, 0.1, 0.2, 0.3, 0.4`. The shipped [`evals/gates.json`](../evals/gates.json) enforces `100%` attainable list fill, `100%` attainable cluster coverage, `100%` hit rate (`>= 1` relevant item per case), and positive NDCG margins (`>= 0.01`) over both `nonpersonalized` and `shuffled` controls.

---

## Verify hybrid retrieval

```sh
uv run --locked --group eval python -m evals hybrid \
  --gates evals/hybrid-gates.json \
  --output hybrid-result.json \
  --plot hybrid-result.png
```

[`evals/hybrid.py`](../evals/hybrid.py) expands the 16-item catalog with 192 Cartesian-product distractors (**208 documents**) and encodes every document and query into three spaces: whole-text Granite `dense` (384-d), `TfidfVectorizer` `terms` (sparse), and 3-word Granite chunk matrices `phrases` (multivector MaxSim). It trains an isolated in-memory VW CCB fixture on the 8 development profiles (32 sampled slates) and evaluates 12 retrieval strategies on **8 held-out queries**:

- Single spaces (`dense`, `terms`, `phrases`), `dense_sparse`, Reciprocal Rank Fusion (`rrf` summing $\frac{1}{60 + \text{rank}}$ across positive lists to depth 64), exhaustive 3-space fusion (`exact`), two-stage shortlist fusion (`cascade`), sampled `prior_feed`, `fixture_vw` (CCB), and three negative controls (`random`, `empty`, `shuffled`).
- [`evals/hybrid-gates.json`](../evals/hybrid-gates.json) verifies `dense` NDCG@5 $\ge 0.99$ and `cascade` **`candidate_recall` $\ge 0.95$** across all 8 queries (measuring the fraction of `exact` top-5 items preserved in `cascade`'s bounded reranking pool; current `1.0.0` achieves `1.000` recall and `0.9789` NDCG@5).

### Verify multi-hop graph retrieval

```sh
uv run --locked --group eval python -m evals graph \
  --gates evals/graph-gates.json \
  --output graph-result.json --plot graph-result.png
```

The [offline fixture](../evals/graph.py) combines 319 published documents, 131 unpublished hubs, 32-dimensional topic vectors and a `relations-v1` graph. It reserves five development queries for the VW signal model and a shuffled-label control. The 40 held-out queries cover shared cast, new tags reached from ten movies, tracks on sibling albums, directed creator endorsements and dislikes that overlap a favorite genre. Dense features deliberately favor distractors in the cross-topic cases.

- `ndcg` and `recall` measure the top five for each method. The one-hop control returns only directly linked candidates. `via_accuracy` checks the returned hybrid items against the authored bridge IDs.
- `feed_ndcg` averages 20 matched random seeds per query using the serving mask and epsilon draw on each fixed set of scores. The hybrid combines one part dense with four parts graph.
- [CI gates](../evals/graph-gates.json) also check that one-way links never give spam posts a positive score, that the 300-item hub does not spread to unrelated tracks, and that the disliked actor's other films receive negative scores.

These synthetic judgments test the multi-hop retrieval, anti-spam, and bridge-provenance rules (see [Research Foundation §9.4](research.md#94-multi-hop-relational-graph-retrieval--bridge-provenance-evalsgraph)). Measure predictive quality separately on the historical data below.

### Verify dense-first & signed multi-interest retrieval (`adaptive`)

```sh
# Tune or inspect on the 24-case validation split
uv run --locked --group eval python -m evals adaptive \
  --split validation \
  --gates evals/adaptive-gates.json \
  --output adaptive-val.json \
  --plot adaptive-val.png

# Run single-touch final verification on the reserved 24-case test split
uv run --locked --group eval python -m evals adaptive \
  --split test \
  --gates evals/adaptive-gates.json \
  --output adaptive-test.json \
  --plot adaptive-test.png
```

[`evals/adaptive.json`](../evals/adaptive.json) evaluates 32 documents (16 hobby guides + 16 confusable SKU/entity pairs such as `A17X`/`A17Y` and `MiraVale`/`MiraVela`) across three query regimes (`semantic` paraphrases, `multi` signed profiles with **two positive hobbies `[+1.0, +0.8]` and one explicit dislike `[-1.0]`**, and `exact` alphanumeric identifiers). For each split (24 cases × 30 matched random draws), it verifies **exact 24/24 ordering parity** between an unweighted policy's resolved `default` strategy and explicit `dense`, full list fill, positive gains over `empty` and `shuffled` controls, and 1,000-draw bootstrap 95% intervals against unweighted `equal` 3-space fusion.

---

## Evaluate recorded feeds

Audit a live or archived SQLite snapshot for a single `(app, surface, revision)` scope:

```sh
uv run --locked --group eval python -m evals report \
  --db .tiny-rec/quickstart.sqlite \
  --app demo \
  --surface first-feed \
  --revision 1 \
  --output report.json \
  --plot report.png
```

Optional temporal and annotation flags:
- `--as-of TIMESTAMP`: Upper bound on decision creation, event occurrence, and server receipt (prevents late-arriving future events from leaking into historical reconstructions).
- `--since TIMESTAMP`: Restricts feed quality aggregation to decisions in `[since, as_of]` while using pre-`since` feeds to compute `previous_feed_overlap` and the pre-period 80% Pareto popularity head (`long_tail_visible_share`).
- `--judgments grades.json`: Exhaustive relevance grades `{request_id: {eligible_doc_id: grade_0_to_30}}`. Every historically eligible document in an annotated request must be graded explicitly; unannotated requests may be omitted freely (omit any `request_id`s belonging to actors removed via profile deletion). Never assign grade `0` merely because an unshown item lacked user clicks.
- `--references refs.json`: External baseline orderings and preference-shift annotations per `request_id`:
  ```json
  {
    "request-a": {
      "baselines": {"nonpersonalized": ["article-z", "article-x", "article-y"]},
      "shift": {
        "id": "switched-to-photo",
        "at_interaction": 2,
        "new": ["article-x"],
        "stale": ["article-z"],
        "retained": ["article-y"]
      }
    }
  }
  ```
- `--train-end TIMESTAMP`: Adds temporal learning curves (`prediction.curve`) refitting 10-second visit scorers across sample-size prefixes `10..1000` on visits $\le \text{train\_end}$ and evaluating log loss, Brier, PR-AUC, and ECE on visits $> \text{train\_end}$.

### Reading the `evals report` Metric Hierarchy

- **Ranking (`requested`, `at_k` for $K \in \{1, 3, 5, 10, 20\}$)**: Exponential-gain `ndcg`, cluster-deduplicated `cluster_ndcg` (crediting only the first item per cluster against each cluster's best grade), `precision`, `recall`, `hit`, `mrr`, `grade_regret`, `candidate_recall_64`, `greedy_ndcg`, and `gain_over_greedy` (plus `signed_ndcg` in `evals.metrics` for signed valence benchmarks).
- **Variety & Geometry**: `fill`, `attainable_fill`, `empty`, `distinct_clusters`, `unique_cluster_ratio`, `cluster_coverage`, `avoidable_repeats`, `max_run`, `adjacent_repeat_rate`, sliding `window_3_clusters` / `window_5_clusters`, `pair_coverage`, Intra-List Distance (`ild` $= 1 - \overline{\cos}$), `max_pair_similarity`, `near_duplicate` ($\ge \text{similarity}$), `adjacent_similarity`, and `interest_coverage` / `weighted_interest_coverage`.
- **Novelty, Discovery & Serendipity (`cards`, `by_position`, `by_exposure`)**: Distinguishes `unseen_in_log` from verified `unseen` (non-null only when `history_complete: true`), `uninteracted`, `fresh`, `historical_novelty`, `recent_novelty`, `unexpected`, `first_seen_success`, `discovery_success` (positive mature objective on a verified first-seen, uninteracted, unexpected card), `exploration_success` (on `intent == "discovery"` slots), and `serendipity` (successful discoveries divided by requested depth).
- **Catalog Health, Fatigue & Cohorts (`inventory`, `actors`, `segments`, `warm_minus_cold`, `trajectories`)**: Previous-feed Jaccard overlap, exposure `gini`, catalog Shannon `entropy_bits`, `top_1pct_share`, `long_tail_visible_share`, $O(|V|)$ `inter_user_overlap`, day `1/7/30` request return rates, equal-user macro means, `warm_minus_cold` (`history >= 10` vs `history_0`), and preference-shift adaptation trajectories (`interactions_to_first_personalization_gain`, `interactions_to_new_preference_hit`, `new_recall`, `stale_recall`, `retained_recall`).

---

## Test retrieval signals

Before training or promoting a multi-space VW predictor (`signals` or `personal`), test whether individual retrieval spaces improve out-of-time action prediction on mature, coverage-confirmed displays:

```sh
uv run --locked --group eval python -m evals signals \
  --db "$DB" --app "$APP" --surface "$SURFACE" --revision "$REV" \
  --train-end "$CUT" --as-of "$END" \
  --vw-mode signals \
  --output signals.json \
  --plot signals.png
```

`evals signals` fits VW in memory on mature labels known at `CUT` ($\le 20$ latest decisions/actor) and scores decisions created strictly after `CUT` whose outcome windows closed by `END`:
- **`models`**: Compares `signals` (reference model) against `rate` (constant training base rate), `prior` (1D VW logistic calibrated on the fixed fused prior alone), `personal` (or `pooled` when `--vw-mode personal` is tested), and `shuffled` (permuted training labels), reporting `log_loss`, `brier`, `pr_auc_ap`, 10-bin reliability `calibration`, `ece`, and 500-resample paired actor-cluster bootstrap intervals (`actor_bootstrap_95`, `actors_worse_with_signals`).
- **`without_space`**: Refits up to 8 top spaces leaving one space out at a time. A positive `loss_minus_signals` with a positive `actor_bootstrap_95` lower bound indicates that removing that space measurably degraded held-out log loss.

### Check on historical movie ratings

To exercise `signals` and `personal` predictors offline on real human ratings without backfilling synthetic Tiny Rec impressions, pass an authorized copy of [MovieLens Latest Small](../simulations/README.md#optional-research-catalogs) (`100,836` timestamped ratings across `610` users and `9,742` films, verified by SHA-256):

```sh
uv run --locked --group eval python -m evals ratings \
  --input .tiny-rec/simulations/catalogs/movies \
  --split validation \
  --output ratings-val.json \
  --plot ratings-val.png
```

[`evals/ratings.py`](../evals/ratings.py) divides the timeline at the 60th and 80th percentile timestamps. `--split validation` fits the first 60% and scores the next 20%. `--split test` refits the first 80% and scores the final 20%. The baseline predicts `rating >= 4.0` from trailing 20-item `genre` cosine, release `decade` matches, and Beta(2,2)-smoothed `community` approval. Every rating in a given second is scored before updating viewer histories and community counts.

`with_graph` fits the same examples with an extra graph signal from the viewer's signed history. The graph uses static genre and decade links weighted 0.45 and 0.25, respectively. It adds a unit-weight link to each normalized user tag only after the tag's timestamp. Repeated tags on the same movie count once. Scores use the serving walk and its 75th-percentile calibration across reached movies.

Compare `models.signals` with `with_graph.models.signals` for log loss, Brier score and PR-AUC. The prior stays fixed so removing the graph feature recovers the original baseline. In `with_graph.vs_baseline_signals`, a positive `loss_minus_signals` favors the graph model. The 95% interval resamples whole users. This measures post-watch star-threshold prediction among already-rated movies, where viewers chose which movies to rate and `88%–89%` of `ml-latest-small` titles carry no prior user tags (see the documented null result and diagnostic analysis in [Research Foundation §9.8](research.md#98-negative-results-null-findings--rejected-mechanisms)).

---

## Measure incremental outcomes

Offline ranking metrics and held-out click/save predictors cannot prove that recommendations **caused** incremental user value rather than concentrating exposure on items users would have found organically. To measure causal lift via a host-defined trial:

1. **Publish an Experiment Policy Revision**: Configure a nonzero `objective` and an `experiment` block with a fresh `id` (note: configuring `experiment` disables automatic VW trials on that revision):
   ```json
   {
     "revision": 3,
     "actions": {"save": {"kind": "state", "key": "saved", "weight": 1.0}},
     "objective": {"action": "save", "window_seconds": 604800},
     "experiment": {
       "id": "home-discovery-lift-2026q4",
       "control": "greedy",
       "control_fraction": 0.2,
       "window_seconds": 604800
     }
   }
   ```
   Choose `control` according to the counterfactual question you want answered:
   - `"greedy"`: Measures incremental value of diversity, novelty, exploration, and active learned ranking over greedy content similarity.
   - `"unconstrained"`: Isolates the effect of cluster diversity and unseen/discovery constraints while keeping the active ranker.
   - `"context"` / `"popular"` / `"recent"` / `"random"`: Measures personalization lift over non-personalized baselines.
   - `"no_feed"`: Returns zero items (`"items": []`) to measure the **total incremental lift of showing recommendations** vs. organic app navigation alone (ensure your UI handles an empty slate gracefully).
2. **Freeze Confounders & Close Enrollment**: Keep actor IDs, UI layout, model versions, and action definitions fixed throughout enrollment. Stop new enrollments by publishing a subsequent policy revision without `experiment`, then continue delivering events and organic actions for at least `experiment.window_seconds`.
3. **Attest All-Channel Coverage & Analyze**:
   ```sh
   uv run --locked --no-dev tiny-rec coverage \
     --db "$DB" --app "$APP" --surface "$SURFACE" \
     --start "$START" --end "$END" --all-channels-revision "$REVISION"

   uv run --locked --group eval python -m evals report \
     --db "$DB" --app "$APP" --surface "$SURFACE" --revision "$REVISION" \
     --margin 0.05 --output trial-report.json
   ```

The `experiment` section of `trial-report.json` evaluates an **Intention-to-Treat (ITT)** contrast across **every enrolled actor** (including control users who received `no_feed` or never scrolled a card into view), counting retained acquisitions across **all app channels** during `[enrolled_at, enrolled_at + window_seconds]`. It reports `control_mean`, `treatment_mean`, absolute `delta`, `relative_lift`, two-sided **95% Welch's $t$-interval (`ci95`)**, **80%-power detectable effect (`mde80`)**, exact binomial **Sample Ratio Mismatch (`srm_p`)**, and `conclusion` (`"improvement"`, `"regression"`, `"practically_equivalent"` within `--margin`, or `"insufficient_evidence"` if any actor window is immature/uncovered, model versions changed mid-trial, `< 30` actors/arm, or `srm_p < 0.001`).

---

## Assess policy support (Off-Policy Evaluation)

Every non-deterministic slot draw logs its exact conditional probability $\pi_0(a_j \mid x, a_{<j})$ and hex candidate bitmask `support`. When screening a candidate target policy offline on identical candidate pools, pass `--targets targets.json` to `evals report`:

```json
{
  "request-a": {
    "support_verified": true,
    "conditional": [0.25, 1.0],
    "q_logged": 0.10,
    "v_target": 0.22
  }
}
```

You must independently verify absolute continuous support ($\pi_{\text{target}}(a_j \mid x, h_j) = 0$ wherever logged $\pi_0 = 0$, including on counterfactual prefixes) before setting `"support_verified": true`. `evals.causal.off_policy` computes exact ordered-slate importance weights $w_i = \prod_{j=1}^K \frac{\pi_{\text{target}, j}}{\pi_{0, j}}$ (separated by experiment arm under `ope.by_arm` when an experiment is active) and reports **IPS**, **Self-Normalized IPS (`snips`)**, **Doubly Robust (`doubly_robust`)**, **Effective Sample Size (`ess`)**, weight percentiles, and `largest_share`, marking results `"diagnostic_only"` so high-variance replay estimates are never mistaken for live trial proof.

---

## Measure size and cost

Profile throughput, latency percentiles, SQLite page growth, RSS memory, and training cost on your target hardware and representation mix before sizing a deployment:

```sh
# 1. Pure dense 10,000-document workload
uv run --locked --group eval python -m evals bench \
  --documents 10000 --requests 50 --workers 1 --limit 10 \
  --output bench-10k.json --plot bench-10k.png

# 2. Mixed 3-space workload (256-d dense + 20 sparse terms + 8x32 multivector): cascade vs exact
uv run --locked --group eval python -m evals bench \
  --documents 1000 --requests 40 --dimensions 256 --terms 20 --rows 8 \
  --retrieval-mode cascade --output bench-cascade.json --plot bench-cascade.png

uv run --locked --group eval python -m evals bench \
  --documents 1000 --requests 40 --dimensions 256 --terms 20 --rows 8 \
  --retrieval-mode exact --output bench-exact.json --plot bench-exact.png

# 3. Large-scale 250,000-document & multi-worker concurrency benchmark (SphericalIVF cascade vs exact)
uv run --locked --group eval python -m evals bench \
  --fast-load --documents 250000 --requests 40 --workers 4 --ivf-min-docs 150000 \
  --retrieval-mode cascade --output bench-250k-ivf.json

uv run --locked --group eval python -m evals bench \
  --fast-load --documents 250000 --requests 40 --workers 4 \
  --retrieval-mode exact --output bench-250k-exact.json

# 4. Probe dense IVF lists and include graph discoveries
uv run --locked --group eval python -m evals bench \
  --fast-load --documents 250000 --requests 20 --workers 4 --ivf-min-docs 150000 \
  --edges-per-doc 8 --output bench-250k-graph.json

# 5. Off-copy model training & serialization cost
uv run --locked --group eval python -m evals train-cost \
  --db .tiny-rec/quickstart.sqlite --app demo --surface first-feed --revision 1
```

Pass `--fast-load` on large catalogs to use batched SQLite writes and explicit host topic clusters. Inspect `retrieval.scored` to compare how many vectors `SphericalIVF` (`cascade`) evaluated relative to `exact`. Add `--granite` on a 384-d dense benchmark to include real host-side ONNX text encoding and measure the cached encoder's separate disk and RSS footprint.

`--edges-per-doc` defaults to zero and must be less than the document count. A positive value adds directed ring and hub links, then seeds requests with `d0`. The report separates `edge_indexing` from document writes. `edge_refresh` times the next recommendation after an edge batch, including catalog refresh and ranking. The graph count in `retrieval.scored` includes participating documents with zero scores.
