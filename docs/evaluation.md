# Tiny Rec evaluation guide

Start with three questions. Does each list cover distinct interests? Do users value their new discoveries? Would they have completed the same actions without the recommendations? The first needs only a feed and eligible inventory. The second requires real display and outcome events. The third requires a controlled test.

Run from a source checkout with Python 3.11. Evaluation packages are optional. These commands do not modify a serving database.

```sh
uv sync --locked --group eval
uv run --locked --group eval python -m evals cases --gates evals/gates.json --output cases-result.json --plot cases-result.png
uv run --locked --group eval python -m evals report --db .tiny-rec/quickstart.sqlite --app demo --surface first-feed --revision 1 --output report.json --plot report.png
uv run --locked --group eval python -m evals bench --documents 1000 --requests 50 --workers 2 --limit 10 --output bench.json --plot bench.png
uv run --locked --group eval python -m evals train-cost --db .tiny-rec/quickstart.sqlite --app demo --surface first-feed --revision 1
```

For database commands, first run the example against the [local server](api.md#start-the-service). Use new output paths. JSON goes to stdout unless `--output` is supplied. Plots are optional. `--gates` accepts a JSON object of dotted numeric paths with inclusive `min` or `max` bounds. An empty set, missing evidence or a failed check returns exit 1. Invalid arguments return exit 2. No command activates a serving model. Set latency and quality thresholds against an appropriate baseline for each application. For the shipped fixture the [gates](../evals/gates.json) require full attainable lists, coverage of available groups, at least one relevant result per judged positive case, and a mean relevance advantage over both an empty and a mismatched profile. These are regression checks. The margin is not a claim of statistical significance.

## Start without user data

`cases` runs [a small hand-judged catalog](../evals/cases.json) with the pinned Granite encoder and real selector. Its first use needs the encoder cache or access to download the pinned files. Supply another catalog with `--input`. List every document, the requested limit, at least two seed texts, a mapping from each seed to relevance grades, and optionally a `feed` object. Unlisted documents in **these authored cases** explicitly receive grade zero.

The comparators are random eligible order, TF-IDF, an empty profile, a cyclically shuffled seed, greedy content priors, unconstrained content sampling and the full selector. The exploration sweep holds seeds and judgments fixed while changing the discovery setting. Inspect per-case IDs, failed topics, raw and cluster-aware NDCG and the actual discovery share. At five slots, some settings round to the same slot count. Do not select a production threshold from this fixture alone. Validate near-duplicate pairs and interest thresholds with blinded annotations from each application. Reserve untouched cases for final validation.

## Evaluate recorded feeds

Use a consistent read-only SQLite snapshot. Scope each report to one app, surface and policy revision. Pass ISO 8601 with timezone or Unix seconds for `--as-of`, `--since` and `--train-end`. The first bounds decision time, event occurrence and receipt. The second selects decisions in a reporting period while retaining previous feeds for overlap. Exposure outcomes on those decisions may mature after the period starts, up to the as-of time. Experiment enrollment, training history and telemetry totals use the whole revision up to the as-of time.

Reports skip old decisions without inventory evidence for feed metrics and show `legacy_skipped`. The historical event and training summaries may include them. Publication timestamps are unknown for pre-upgrade items. A missing metric or null value indicates insufficient evidence. Every aggregate mean includes the number of eligible observations. Interpret small samples cautiously.

**Judgments.** To score relevance, pass `--judgments grades.json` with one object per request ID. Each annotated request must grade **every** historically eligible document. A request may be left entirely unjudged. Never grade an unshown document zero merely because it did not receive feedback. For a request with exactly three eligible documents use this format.

```json
{"request-a":{"article-x":3,"article-y":1,"article-z":0}}
```

**Independent baselines and preference shifts.** Optional `--references references.json` supplies independently generated rankings and annotations. Each reference must use the same eligible catalog and information available at decision time. The shift example assumes the change occurred at the second effective non-visibility event. Use the same shift ID on subsequent annotated requests. Include all post-change checkpoints, including misses.

```json
{
  "request-a": {
    "baselines":{"nonpersonalized":["article-z","article-x","article-y"]},
    "shift":{"id":"new-topic","at_interaction":2,"new":["article-x"],"stale":["article-z"],"retained":["article-y"]}
  }
}
```

`trajectories` measures interactions to first positive NDCG gain over the supplied nonpersonalized ranking, interactions to the first new-interest hit, and new, stale and retained recall. Times are conditional on success. The corresponding fractions include failures.

## Read the metrics

- **Ranking.** `at_k` covers 1, 3, 5, 10 and 20 when requested depth allows. `requested` uses each request's limit. NDCG uses exponential gain and log discount. Cluster NDCG credits the first result in each group against the best grade per group. Precision divides by K, recall by eligible positive judgments. Hit rate and reciprocal rank use the first positive. No positives makes recall, NDCG, hit and reciprocal rank undefined. Grade regret is missed top-K utility in grade units. Candidate recall uses the complete logged pool, normally capped at 64 unless a longer feed was requested. Greedy gain uses the same pool, sorted by prior.
- **Variety.** Unique cluster ratio divides represented groups by returned count. Attainable cluster coverage divides by the lesser of requested depth and eligible groups. Avoidable repeats count lost distinct slots at the actual returned length. Read these beside fill, attainable fill, empty rate, pool coverage, runs, adjacent repeats, sliding window coverage, mean cosine distance (ILD), maximum pair cosine and threshold violations. Interest coverage counts represented positive interest groups with and without weights. The threshold is a proxy for human perception.
- **Discovery.** `unseen_in_log`, verified `unseen`, uninteracted items and recently published items answer different questions. Historical novelty is one minus maximum similarity to positive interests. Recent novelty uses recently visible documents still authorized. `cards` counts visible tokens once. First-seen success needs complete history, an observed first display and a mature attributable objective. Discovery success further requires an unexpected item without prior interaction. Serendipity divides successful discoveries by requested depth on fully labeled, history-complete feeds with known preferences. Exploration success uses designated discovery slots. Neither is direct testimony that a user felt surprised.
- **Fatigue and catalog.** Track previous-feed Jaccard overlap, previously returned share, repeat visibility, prior exposure count, time since last display, outcome by exposure number and exposures to success. `inventory` includes zero-exposure items in the union of eligible inventories, item and group coverage, exposure Gini, Shannon entropy in bits and top-percent share. With `--since`, long-tail share excludes the items that accounted for the first 80% of earlier visible tokens, breaking ties by ID. Inter-user overlap is total pairwise intersections divided by total pairwise unions of visible document sets. Time to first visibility in the period is conditional on a known first publication timestamp.
- **Users.** `segments` includes first-feed, signup/profile, anonymous, guest/user, model, experiment arm and prior interaction cohorts. History bins start at 0, 1, 2, 3, 5, 10, 20, 50 and 100 effective app events excluding displays. Warm minus cold compares at least ten with zero. `actors` includes equal-user means, users with no judged hit or below greedy quality, unique visible items and groups, successful discoveries per actor with a qualified opportunity and time from first included request to first positive attributed outcome. Request return on days 1, 7 and 30 requires an elapsed observation window. Request return and fully observed feeds without outcomes are proxies for retention and abandonment. Instrument product sessions separately when required.
- **Feedback.** Inspect negative action incidence, delivery status and error counts for completed clock hours, visibility, immature, uncovered, ineligible or ambiguous labels, and accepted event counts. The negative rate counts initial negative actions even if later undone. Outcome attribution uses corrected state and occurrence revisions, visibility, the configured horizon and [coverage](operations.md). Unknown feedback is never an observed loss. A negative or zero objective weight suppresses positive discovery success metrics.
- **Learning.** The prediction section evaluates frozen logistic versions on mature visits with feature cutoffs after each model's training boundary. With `--train-end`, the evaluator refits earlier prefixes and a probability mapping for fixed contributions on earlier observations only. Later visits measure log loss, Brier loss, average precision (PR summary), reliability bins, expected calibration error and loss reduction versus the training base rate and fixed rule. Prefixes without both classes are skipped. Report the deployed version and user count alongside gains.

## Test retrieval signals

Use a database with a [mapped objective, real displays, token-linked actions and verified coverage](operations.md#learn-which-signals-predict-an-action). Pick a training cutoff `CUT` and a later reporting time `END` before comparing models. Use one app, surface and revision throughout.

```sh
uv run --locked --group eval python -m evals signals --db "$DB" --app "$APP" \
  --surface "$SURFACE" --revision "$REV" --train-end "$CUT" --as-of "$END" \
  --output signals.json --plot signals.png
```

The command opens a read-only snapshot. It fits VW in memory on mature labels known at `CUT`. It evaluates decisions made strictly after `CUT` with outcomes known by `END`. An earlier decision whose outcome arrived late stays out of both sets. The full model and every comparison use the same test cards. Inspect the training and test counts, `test_unmatched` (no space shared with training) and `test_actors_matched`. An insufficient report has no model scores.

- **Prediction.** Lower log loss and Brier loss are better. `models.signals` is the selected predictor, shared by default. Compare it with the training action rate, a VW logistic fit to the fixed prior alone, the alternative reader model and a shuffled-training-label control. Use `--vw-mode personal` to make the reader-specific model the reference instead.
- **Signal value.** `without_space` refits after excluding one space at a time for up to eight spaces with the most training examples. The predictor never receives the fused prior. A positive `loss_minus_signals` means the alternative had higher log loss. For example, +0.02 for audio means removing audio hurt prediction by 0.02. Correlated spaces can substitute for each other. The test holds the logged shortlist fixed.
- **Uncertainty.** `actor_bootstrap_95` gives a paired percentile interval for the loss difference using 500 resamples of whole actors, when there are at least ten test actors. Each card counts equally. `actors_worse_with_signals` counts readers whose mean loss increased with the selected model. Examine sample size, repeated readers, calibration and individual regressions before deciding.
- **Scope.** Visibility, position and the existing policy influence what gets labeled. The predictors fit observed outcomes without inverse propensity weighting. A better prediction does not establish that showing different cards helps users. Use a [controlled comparison](#measure-incremental-outcomes) to measure that effect.

### Check on historical movie ratings

For a separate offline test, use an authorized copy of [MovieLens Latest Small](../simulations/README.md#optional-research-catalogs) from GroupLens. Pass the original ZIP or the pinned cache file below. No source activity is written to Tiny Rec.

```sh
uv run --locked --group eval python -m evals ratings --input .tiny-rec/simulations/catalogs/movies \
  --split validation --output ratings-validation.json --plot ratings-validation.png
```

The target is at least four stars among movies people actually rated. The global 60th and 80th percentile timestamps divide training, validation and final test. Use `--split test` with fresh output paths after choosing the approach. This refits on the earlier 80%. The latest 20 eligible earlier ratings per person train the model. Genre cosine and decade matches use the reader's previous 20 non-neutral ratings. Community approval is the fraction of earlier ratings for that film reaching four stars, smoothed with two successes and two misses. The prior averages available signals. Histories advance after each timestamp, while the fitted model stays frozen. The archive supplies no Tiny Rec impressions and cannot measure recommendation lift.

## Measure incremental outcomes

The following procedure is for a host-defined trial. It disables [automatic VW trials](operations.md#automatic-dense-first-learning) for that revision. Add an experiment to a new [surface policy](api.md#diversity-and-discovery) with a nonzero weighted objective. Keep the experiment ID unique to the trial. For example, this optional policy fragment allocates a fifth of enrolled actors to greedy selection.

```json
{
  "experiment": {
    "id":"reader-discovery-v1",
    "control":"greedy",
    "control_fraction":0.2,
    "window_seconds":604800
  }
}
```

An app, surface, experiment ID and stable actor ID determine the arm. Each actor enters once on its first decision, even if the feed is empty. Controls include `greedy` (same scoring rules before discovery adjustments), `unconstrained` (the active selector without feed constraints), `random`, `recent`, `popular` (historical visibility), `context` (no personal inputs) and `no_feed`. **The last intentionally returns zero items.** Use it only when your host supports an empty response. A comparison with greedy measures value over greedy, not value over having no recommender.

Plan the sample size, meaningful effect, stopping date, observation period, accepted changes in latency and negative feedback, and optional equivalence margin in advance. Keep actor identity, UI, traffic allocation, logging, model versions and objective semantics fixed. Do not promote a model during a test. VW training skips control decisions. Shared preference models, effects on other users, popularity feedback, switching identities and overlapping experiments can still confound the result. Use isolated applications if needed. Stop enrolling by moving to a new policy revision and keep reporting corrections and organic outcomes.

Only after verifying complete capture of the target across the entire app, including **organic** behavior and both arms, attest the actual closed interval. Replace the placeholders below. Ordinary surface coverage alone is insufficient for lift.

```sh
tiny-rec coverage --db "$DB" --app "$APP" --surface "$SURFACE" --start "$START" --end "$END" --all-channels-revision "$REVISION"
uv run --locked --group eval python -m evals report --db "$DB" --app "$APP" --surface "$SURFACE" --revision "$REVISION"
```

The trial uses all matched app outcomes in each actor's fixed window after assignment. States count newly retained document preferences. Outcomes count unique confirmations still in force. Observations count distinct effective event IDs. Use a consistent action name and kind or the same state key across surfaces. Include every assigned actor, even with no visible cards. The report includes counts and means, completion fractions, treatment minus control, relative lift when defined, Welch 95% interval, approximate 80%-power detectable difference and an exact sample-ratio test. Negative objectives reverse the preferred direction. Use `--margin` in absolute native outcome units for equivalence. Results remain inconclusive for missing or immature windows, changing model pairs, a sample-ratio p-value below 0.001, fewer than 30 actors per arm or no variance. This floor cannot establish adequate power. Use stronger methods for sparse, highly skewed or dependent outcomes. No automatic release is performed.

## Assess policy support

Slot propensities describe selection conditional on the recorded candidate pool and ordered prefix. `support` is a hex bitset over zero-based candidate indexes before each draw. Slot entropy is in bits. Deterministic order given the retrieved pool has conditional probability one. The selection intent records discovery, established interest, ranking, fallback or control. A feed's signed reward sums the objective weight times each binary label and is unavailable for partially observed feeds.

Optional `--targets targets.json` uses external target probabilities for each recorded ordered prefix. Supply **every** selected nonempty decision. A two-slot record could look like this.

```json
{"request-a":{"support_verified":true,"conditional":[0.25,1.0],"q_logged":0.1,"v_target":0.2}}
```

Verify independently that the target cannot select any unsupported action, including on unobserved prefixes, and that the candidate generator and eligible population are unchanged. This is an explicit assumption. Chosen action probabilities alone cannot establish it. For experiment revisions the evaluator keeps the two arms separate under `ope.by_arm` because their candidate pools and support may differ. Use the same slate reward units for both optional out-of-sample reward predictions. The evaluator reports joint ordered-slate IPS, self-normalized IPS, doubly robust estimates when predictions are complete, effective sample size, weight distribution and largest normalized weight. Missing rewards or support evidence suppress estimates. Extreme weight concentration or limited overlap makes a numerical estimate unreliable. Treat these diagnostics as screening evidence only.

## Measure size and cost

`bench` exercises actual endpoints in process with a temporary SQLite database, fixed vector inputs by default and no invented user preferences. Use `--granite` to include real text encoding on a small fixed corpus. Vary document count, request count, workers and feed length in separate invocations. Start small and check available memory before scaling. Exact inferred grouping can be expensive on a large uncached catalog. Repeatedly changing authorized subsets increases the number of persisted snapshots. Benchmark the deployment's real inventory patterns.

Compare indexing, first request, warm feeds, returning feeds, events and database reopening. The report includes throughput, CPU time, latency percentiles, RSS, model cache sizes, installed distribution file sizes, SQLite page growth and integrity. Disk and memory deltas are estimates including allocator and page effects. Runtime package totals exclude the Python interpreter, operating system, virtual environment overhead and development packages. SQLite figures exclude WAL sidecars. The serving timing in a ledger entry excludes network time, lock acquisition and the final decision write. The API benchmark includes the test client and request handling, with no network hop.

`train-cost` copies the database into a private temporary directory before timing both model training paths, artifact sizes and activation. Process peak memory is cumulative. Training can return insufficient data. Protect temporary storage and reserve enough disk for the copy. Only use authorized, de-identified records for shared evaluations.

## Reproduction

Keep the repository commit, encoder revision, input catalogs, cluster policy, time split, actor cohorts, judgments, seeds, telemetry attestations and exact commands with each report. Store private ledgers and outputs outside version control. The hand-judged fixture checks behaviors and tradeoffs. Positive real-world effects require independent evidence.

## Verify hybrid retrieval

```sh
uv run --locked --group eval python -m evals hybrid --gates evals/hybrid-gates.json --output hybrid.json --plot hybrid.png
uv run --locked --group eval python -m evals bench --documents 1000 --requests 40 --dimensions 256 --terms 20 --rows 8 --retrieval-mode cascade --output cascade.json --plot cascade.png
uv run --locked --group eval python -m evals bench --documents 1000 --requests 40 --dimensions 256 --terms 20 --rows 8 --retrieval-mode exact --output exact.json --plot exact.png
```

The [hybrid fixture](../evals/hybrid.json) holds out eight new queries on the existing authored catalog plus 192 unrelated, generated titles. Unlisted IDs are graded zero. The host-side example uses whole-text Granite vectors, TF-IDF weights and matrices of three-word Granite phrase vectors. This checks MaxSim mechanics without claiming the performance of a trained ColBERT encoder. The first use requires the optional model cache or network access.

The gate requires mean recall of at least 95% over all eight cases. For each query, measure how many of the five highest-scoring items under exhaustive fusion survive in the final cascade candidate pool. Inspect individual misses in `details`. The greedy controls compare dense, sparse, phrase, dense plus sparse, exact and cascade scores. The reciprocal rank fusion baseline sums `1 / (60 + rank)` across the three positive-scoring lists to depth 64. Random, empty and cyclically rotated inputs are controls. The full feed and fixture VW use the selector's sampling and diversity constraints. The VW fixture uses development judgments as deterministic rewards solely in memory to exercise feature training. It does not represent observed user outcomes or change any service model.

The default benchmark measures an unseeded dense catalog. Adding `--terms` or `--rows` supplies a fixed temporary query, explicit per-item groups, the specified sparse coordinate count or a matrix of that many 32-dimensional rows. Compare modes on identical shapes and concurrency. The optional `--granite` run includes host encoding in indexing time. Model cache size is reported separately from the service's runtime dependencies.

For mixed feeds, `pair_coverage` is the fraction of pairs sharing an enabled space. Inter-item diversity, maximum similarity and adjacent similarity exclude incomparable pairs. When no comparison is possible these metrics are null. A missing interest comparison alone cannot establish a discovery.

## Verify dense-first retrieval

Run the README adaptive check for validation. After freezing the implementation, repeat with `--split test` and fresh output paths. The fixture contains 16 semantic paraphrases, 16 combinations of two positive and one negative interests, and 16 exact identifier requests. The first eight in each category are for validation. The remainder are for final review. The catalog and some component interests are shared. Grades come from the fixture, with all other documents graded zero.

Compare the resolved default with an explicit dense policy, sparse, phrase MaxSim, equal and 2:1:1 blends, reciprocal rank fusion, random, empty and rotated interests. The feed comparison recomputes grouping per strategy and averages 30 matched draws per case. The interval resamples whole cases within each category. Require exact ordering parity with explicit dense selection, full lists and a positive relevance gap over both interest controls. Inspect losses in `details`. These checks measure authored relevance. They provide no estimates of behavioral lift.

The disposable integration tests exercise shadow evidence, time splits, reader-specific eligibility, automatic trials, all-channel outcome accounting, failed promotion and rollback. Run `uv run --locked --group eval pytest -q tests/test_adaptive.py tests/test_hybrid.py` to repeat them.
