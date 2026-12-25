# Operating Tiny Rec

The service keeps its catalog, events, decisions, and model versions in one SQLite database. Use the same `--db` path for the server and the operations you run against it. These examples use the [API guide’s server](api.md#start-the-service) and the first-feed example run against it.

```sh
DB=.tiny-rec/quickstart.sqlite
rec() { uv run --locked --no-dev tiny-rec "$@"; }
rec versions --db "$DB" --app demo --surface first-feed --revision 1 --model logistic
rec versions --db "$DB" --app demo --surface first-feed --revision 1 --model vw
```

Each command prints JSON. An active version of `0` means the logistic scorer uses the app's configured weights, or the ranker uses the content score directly. Version zero no longer runs synthetic training. Existing active models and eligible retries still work. Use a new revision for a new experiment after upgrading. The API can serve recommendations from this state.

## Inspect a decision or a visit

Set `REQUEST_ID` to the ID your backend sent to `/v1/recommend`. The first-feed example prints it. The result contains the original response, candidate set, selected items, and conditional selection probabilities.

```sh
rec inspect --db "$DB" --app demo --surface first-feed --revision 1 --request-id "$REQUEST_ID"
```

For a visit, use a qualified actor ID such as `user:reader-7`, the host document ID, and the visit ID used in its observation events. A feature snapshot becomes available ten seconds after the first mapped observation if the required evidence arrived in time. The scorer reads evidence received by that cutoff. A visit can also be identified by an unambiguous impression token. Set `ACTOR`, `DOC`, and `VISIT` to values from that visit.

```sh
rec inspect --db "$DB" --app demo --surface first-feed --revision 1 \
  --actor "$ACTOR" --document "$DOC" --visit "$VISIT"
```

Add `--version N` to inspect a frozen logistic scorer, or `--version 0` for the fixed rules. `--as-of` accepts a Unix timestamp or an ISO 8601 date and time with a timezone. A `null` visit response means no matching snapshot was available by that time.

## Automatic dense-first learning

New surfaces use the dense prior when they have a comparable dense signal. Signed feedback still adjusts the next request immediately. Separately, the server learns to predict the configured action from individual signals. It does not write percentages into your policy.

**Before enabling trials**, decide whether this app can report displays, corrections and organic outcomes reliably. On a new unweighted surface, a nonzero objective enables automation by default. Set `feed.adaptive` to `false` before collecting feedback if you want fixed dense retrieval. Existing surfaces need an explicit opt-in. Host weights, a host experiment or `dense_first: false` disable automation.

Use the same database and identity as the server. To check progress on the first-feed example, run the following commands after defining `rec` and `DB` above.

```sh
rec learning-status --db "$DB" --app demo --surface first-feed --revision 1
rec inspect --db "$DB" --app demo --surface first-feed --revision 1 --request-id "$REQUEST_ID"
```

The status includes the active version, serving mode, observed counts, training and validation requirements, last evaluation and trial history. The inspection output may contain sensitive user preferences. The private decision record separates `signals` used during ranking from `shadow_signals` measured after selection on at most 64 returned cards. The sample uses the decision seed. A missing signal differs from a measured zero. Temporary vectors are never saved as training inputs.

### Supply complete observation windows

Send token-linked `$visible` events and outcomes, including corrections. Keep reporting activity that occurs outside the feed. Set `START` and `END` to the limits of a verified closed interval. Use Unix seconds or timestamps with timezones.

```sh
rec coverage --db "$DB" --app demo --surface first-feed --start "$START" --end "$END" --all-channels-revision 1
```

Repeat this as intervals close. Attest only periods when **all relevant channels**, including organic activity, were recorded. Leave gaps around interruptions. Omit the last option if only impression-linked telemetry is complete. This permits predictive training but cannot establish trial success. Server uptime alone establishes neither kind of coverage. An unseen item, incomplete window, control assignment or already-held preference cannot create a negative training example.

### How a candidate earns traffic

1. The HTTP service checks every five minutes. It fits at most hourly per app, surface and revision after at least 20 additional eligible decisions. It uses a read snapshot, a per-surface lease, and short transactions to publish the result. The first fit also needs the separate validation sample below.
2. Training uses at most 20 eligible decisions per reader and requires at least 20 decisions, 10 readers, five actions and five non-actions. The later sample uses the last quarter of decisions or 100 decisions, whichever is larger, split on whole timestamps after the preceding fit. It requires 100 decisions, 20 readers and 10 examples of each label. Earlier labels must have matured at the training cutoff.
3. The worker checks up to eight additional spaces by training coverage. To admit one, at least ten validation cards must contain it and withholding it must increase log loss with a positive lower bound on a paired 95% reader bootstrap interval. The final model must beat the incumbent by the same interval rule, and beat the calibrated dense prior, training rate and shuffled labels. Reject a Brier loss increase over 0.01 or log loss increase over 0.01 for new or returning readers with at least ten examples.
4. A shared VW predictor competes first. A personal challenger must also beat a freshly fitted shared predictor for returning readers. Its trial covers only readers with at least ten earlier eligible decisions. New and unsupported readers keep the shared version. Additional spaces can each propose up to a quarter of the dense shortlist size. In cascade mode pooled matrix rows propose extra items for MaxSim. The model scores the union before the final shortlist, preserving authorization, diversity and discovery.
5. For 14 days the service assigns 10% of eligible readers to the challenger and the rest to the incumbent by stable hash. Assignments and model versions survive restarts. Enrollment closes before evaluation. Wait another objective window for all outcomes. The comparison counts retained objective acquisitions from all channels in one fixed window per assigned reader, starting at assignment, including readers who never viewed a result. A negative objective reverses the preferred direction.
6. Full adoption requires complete all-channel coverage, stable versions, at least 30 readers per arm, a sample-ratio test p-value of at least 0.001, and a favorable 95% Welch interval excluding zero. The challenger’s internal p95 must be at or below the greater of 38 ms and 1.25 times the incumbent’s p95 plus 1 ms. Average fill and the share of readers with negative feedback may each worsen by at most one percentage point. Otherwise keep the incumbent. Small feeds may stay on dense indefinitely.

The latency check uses elapsed time from the start of recommendation processing to just before the decision write. It excludes the write and network time. When the worker evaluates these safeguards, `learning-status` shows both arms in `result.p95_ms` (incumbent first) and the applied limit in `result.p95_limit_ms`. An incumbent at 19.79 ms allows 38 ms, while one at 40 ms allows 51 ms.

A trial on one surface estimates the outcome for that assignment, population and period. Shared profiles, overlapping experiments in the host and repeated comparisons can affect interpretation. Keep identity, UI, action definitions and measurement stable. A prediction check by itself establishes no incremental benefit.

### Freeze, resume and rollback

```sh
rec freeze --db "$DB" --app demo --surface first-feed --revision 1
rec resume --db "$DB" --app demo --surface first-feed --revision 1
rec rollback --db "$DB" --app demo --surface first-feed --revision 1 --model vw
```

Freeze cancels a pending trial and keeps the active model. Resume restarts learning, with fresh evidence required for another attempt. Manual VW promotion and rollback freeze automation. Roll back a manual VW model before resuming. Automatic candidates must pass their trial before they can be selected manually. A failed model draw falls back to the content prior and freezes updates. Check the decision audit and version history before resuming.

Back up the database before upgrading. Initialization adds surface defaults, worker state, reader eligibility and trial tables. Existing policy bodies, decision history and model versions stay intact. To revert to a pre-adaptive build, restore the matching backup and account for subsequent writes. A new policy revision cancels the old trial and starts its own learning history. Use a new request ID for a fresh decision.

## Train and activate a model

For manually managed feeds, the server uses your current model until you explicitly activate another version. Each model belongs to one app, surface and policy revision. The logistic model estimates the chance of the target action. Its interest contribution is twice the difference from the training rate, clipped to −1 through 1, then multiplied by the signed objective weight. A likely dismissal should reduce interest. An activated VW model chooses the ordered feed. New VW training starts from recorded outcomes. Check a candidate before activating it.

Set `START` and `END` to the limits of a closed interval when the host reliably captured the policy's target action. Use Unix seconds or timestamps with a timezone. Record separate intervals around gaps.

```sh
rec coverage --db "$DB" --app demo --surface first-feed --start "$START" --end "$END"
MODEL=logistic  # or vw
rec train --db "$DB" --app demo --surface first-feed --revision 1 --model "$MODEL"
rec versions --db "$DB" --app demo --surface first-feed --revision 1 --model "$MODEL"
```

Training uses recorded events after their outcome windows close. If the data is insufficient, no version is created. A trained version has been fitted to those events. Its effect on future recommendations is unknown. Training holds a SQLite write transaction, so run it during a quiet period.

Set `VERSION` to the version number you intend to serve. Activation requires the same active model that was in place at training time.

```sh
rec promote --db "$DB" --app demo --surface first-feed --revision 1 --model "$MODEL" --version "$VERSION"
```

To restore the previous active version, run the following command.

```sh
rec rollback --db "$DB" --app demo --surface first-feed --revision 1 --model "$MODEL"
```

## Learn which signals predict an action

Suppose a feed mixes image similarity, keyword matches and audio similarity. To learn which of these predicts a save, publish them under separate space IDs. Set a [surface objective](api.md#start-the-service) with a nonzero weight and a window for the save. A single combined vector hides the individual contributions from the learner.

1. Report `$visible` with the impression token when the card actually appears. Link the target action to that token. Keep sending corrections and organic activity. State objectives follow a Boolean key across action names and policy revisions. If several rating actions share a key, set [`objective.positive_weight_only`](api.md#start-the-service) to `true` to count only retained positive ratings.
2. [Record coverage](#train-and-activate-a-model) only for intervals when target events were reliably collected. An undisplayed result, a control decision, an open window or a gap in coverage provides no training label. A covered display with no attributed action by the deadline can supply a negative. The model uses corrected outcomes as known at the training cutoff.
3. [Check held-out predictions](evaluation.md#test-retrieval-signals) first. Start with the shared model. If the check looks useful, train a candidate using the same scope and cutoff. Replace the variables below with your database, application, surface, revision and cutoff.

```sh
uv run --locked --no-dev tiny-rec train --db "$DB" --app "$APP" --surface "$SURFACE" \
  --revision "$REV" --as-of "$CUT" --model vw --vw-mode signals
```

| VW training mode | What it learns |
| --- | --- |
| `ccb` (default) | A conditional bandit using logged actions, masks, signed rewards and selection probabilities |
| `signals` | A shared logistic predictor of the target action on displayed cards, using each space's presence, similarity, positive and negative affinity, and interactions with configured context |
| `personal` | The same predictor plus hashed reader-by-space terms. Try this separately when readers return often enough to evaluate it. |

Both predictors use the original decision-time features, including measured zeros. They skip cards without comparable signals and keep the latest 20 usable decisions per actor. Training requires at least 20 retained decisions across 10 actors, with at least five actions and five non-actions. These are minimums for fitting. Check `counts`, `retained` and `train_shortfalls` when the status is `insufficient_data`. With sufficient data, `signals.spaces` counts training examples containing each space. It does not measure importance.

The models share the existing `--model vw` version history. For manually trained candidates, only [explicit promotion](#train-and-activate-a-model) changes serving. Retrain to include new events or corrections. Keep the service and CLI on compatible builds and roll back signal models before downgrading to a build that only understands CCB. Protect the database and model files as user data. Hashing can produce collisions and provides no anonymity guarantee.

For manually trained models, the configured prior still determines the shortlist. The predictor orders candidates within each slot's existing constraints by the predicted action probability minus the training action rate, multiplied by the signed objective weight. A negative objective favors lower probabilities. Candidates with no trained space have neutral utility. Ties use the original content prior, so a request without usable signals keeps the content order and exploration. The selector still draws uniformly from the slot mask 15% of the time and logs the full conditional probability of the selection.

Use `inspect --request-id` to see a scored candidate's `objective_probability` alongside its unchanged `prior`. The slot's `probability` is the chance of selecting that card. These diagnostics stay out of HTTP responses.

## Prune and compact ledger history

Each `/v1/recommend` decision records an audit snapshot and impression tokens. On long-running deployments, periodically prune matured historical decisions and unreferenced inventory snapshots, and optionally compress retained decision audits with `zlib`:

```sh
rec prune --db "$DB" --retention-days 30 --compact-audits --dry-run
rec prune --db "$DB" --retention-days 30 --compact-audits
```

`prune` requires a retention horizon of at least 24 hours and automatically protects decisions still inside the 24-hour idempotency replay window, an open surface `objective` or `experiment` horizon, or a currently running adaptive trial. Compacted audits remain readable to `inspect`, `train`, adaptive validation and offline `evals`. Add `--vacuum` during a maintenance window to checkpoint the WAL and reclaim free SQLite pages on disk.

## Upgrading from 0.1

Version 1.0 (and 0.2) accepts host-generated vectors. The five HTTP paths and response shapes are unchanged. Remove `encoder=` from calls to `create_app` and move text encoding into your publisher. Identical retries of a committed text payload still work while its revision is current. Changed content needs a higher revision and vectors.

1. Stop old writers. Keep a consistent SQLite backup and the previous package. Rehearse on a copy. Opening a database with 1.0 adds a vector layout column and an app-scoped space registry. Do not run 0.1 and 1.0 against the same file.
2. Existing 384-dimensional vectors are readable in the isolated `__tiny_rec_legacy_384__` space. This reserved name cannot be supplied by publishers or query vectors. Old items continue to match each other via seed IDs and feedback. They won't match new host spaces until you identify or replace them.
3. If you know **all** unidentified items in one app share the exact same preprocessing and model, explicitly assign that verified ID. This changes no vector bytes or historical decisions. Otherwise republish each item with a higher revision from the original host data. The compact database may not contain original text.
4. Verify decisions, exposures and model versions before resuming traffic. Use a new policy revision for changed model combinations or experiments. To revert the database format, restore the backup alongside the old package. Account for writes since that backup before reverting.

Example for an app known to have used the original bundled Granite configuration, on a stopped service and a copy named `upgrade.sqlite`:

```sh
uv run --locked --no-dev tiny-rec claim-legacy --db upgrade.sqlite --app demo \
  --space-id 'ibm-granite/granite-embedding-97m-multilingual-r2@d0638e6c9b1f30388df3fd3187951b547c422883/cls-l2-512'
```

Check the updated count. A repeated claim has no effect. The command cannot determine the original model from the bytes. Assigning an incorrect ID would mix unrelated vectors. To change models later, use a new space ID, publish both representations during backfill, select the new space in a policy revision, then remove old parts with subsequent document revisions.

## Inspect hybrid retrieval

`inspect` records the policy settings, scored spaces, temporary query counts, number of items scored per space, reranking pool size, candidate features and slot evidence. A signal contains the strongest raw part match, the strongest normalized similarity, and separate signed contributions. Absence of a signal differs from a measured zero. These are internal diagnostics and may reveal sensitive preferences.

The VW conditional bandit uses feature version 2 for new models. It includes per-space presence, match strength, signed affinity, retrieval type, exposure and interest coverage alongside the prior and existing metadata. Selected context fields interact with retrieval features. Earlier models use their original feature layout. Training uses recorded evidence and the original conditional probabilities. The document length feature retains historical counts and is zero for new vector-only publications. Compare a newly trained candidate to fixed weights on the same population before promotion.
