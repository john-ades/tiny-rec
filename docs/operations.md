# Operating Tiny Rec

The service keeps its catalog, events, decisions, and model versions in one SQLite database. Use the same `--db` path for the server and the operations you run against it. These examples use the README's database, app `demo`, surface `home`, and policy revision `1`. [First-feed setup](../README.md#get-your-first-feed).

```sh
DB=.tiny-rec/quickstart.sqlite
rec() { uv run --locked --no-dev tiny-rec "$@"; }
rec versions --db "$DB" --app demo --surface home --revision 1 --model logistic
rec versions --db "$DB" --app demo --surface home --revision 1 --model vw
```

Each command prints JSON. An active version of `0` means the logistic scorer uses the app's configured weights, or the VW selector uses its initial content-based policy. The API can serve recommendations from this state.

## Inspect a decision or a visit

Set `REQUEST_ID` to the ID your backend sent to `/v1/recommend`. The first-feed example prints it. The result contains the original response, candidate set, selected items, and conditional selection probabilities.

```sh
rec inspect --db "$DB" --app demo --surface home --revision 1 --request-id "$REQUEST_ID"
```

For a visit, use a qualified actor ID such as `user:reader-7`, the host document ID, and the visit ID used in its observation events. A feature snapshot becomes available ten seconds after the first mapped observation if the required evidence arrived in time. The scorer reads evidence received by that cutoff. A visit can also be identified by an unambiguous impression token. Set `ACTOR`, `DOC`, and `VISIT` to values from that visit.

```sh
rec inspect --db "$DB" --app demo --surface home --revision 1 \
  --actor "$ACTOR" --document "$DOC" --visit "$VISIT"
```

Add `--version N` to inspect a frozen logistic scorer, or `--version 0` for the fixed rules. `--as-of` accepts a Unix timestamp or an ISO 8601 date and time with a timezone. A `null` visit response means no matching snapshot was available by that time.

## Train and activate a model

The server uses your current model until you explicitly activate another version. Each model belongs to one app, surface and policy revision. The logistic model estimates interest from visits. VW chooses the ordered feed.

Set `START` and `END` to the limits of a closed interval when the host reliably captured the policy's target action. Use Unix seconds or timestamps with a timezone. Record separate intervals around gaps.

```sh
rec coverage --db "$DB" --app demo --surface home --start "$START" --end "$END"
MODEL=logistic  # or vw
rec train --db "$DB" --app demo --surface home --revision 1 --model "$MODEL"
rec versions --db "$DB" --app demo --surface home --revision 1 --model "$MODEL"
```

Training uses recorded events after their outcome windows close. If the data is insufficient, no version is created. A trained version has been fitted to those events. Its effect on future recommendations is unknown. Training holds a SQLite write transaction, so run it during a quiet period.

Set `VERSION` to the version number you intend to serve. Activation requires the same active model that was in place at training time.

```sh
rec promote --db "$DB" --app demo --surface home --revision 1 --model "$MODEL" --version "$VERSION"
```

To restore the previous active version, run the following command.

```sh
rec rollback --db "$DB" --app demo --surface home --revision 1 --model "$MODEL"
```
