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

## Review training and activation

Training uses the objective in the published policy. Before counting opportunities for that objective, the host attests the closed intervals during which it captured outcomes reliably. Set `START` and `END` to verified timestamps such as `2026-01-08T00:00:00Z`. The interval must already have ended.

```sh
rec coverage --db "$DB" --app demo --surface home --start "$START" --end "$END"
rec weekly-check --db "$DB"
```

A running `serve` checks on Sundays between 03:00 and 04:00 UTC. The on-demand `weekly-check` uses the same logic. It trains on a database snapshot and records one completed review per current surface revision per UTC week. A sparse or inconclusive review can leave the current model active.

| Task | Command |
| --- | --- |
| Train and validate a logistic candidate | `rec train --db "$DB" --app demo --surface home --revision 1 --model logistic` |
| Activate an eligible logistic version | `rec promote --db "$DB" --app demo --surface home --revision 1 --model logistic --version "$VERSION"` |
| Evaluate a VW batch update | `rec train --db "$DB" --app demo --surface home --revision 1 --model vw` |
| Restore the previous active version | `rec rollback --db "$DB" --app demo --surface home --revision 1 --model "$MODEL"` |

Use the eligible candidate number from the logistic review for `VERSION`. Logistic activation is explicit. A VW batch automatically activates the new selector when its validation passes. For rollback, set `MODEL` to `logistic` or `vw` and use `versions` afterward to see the active version. Explicit user state such as a bookmark retains its configured weight after logistic activation.

## Run the optional simulator

From a checkout, enable the `simulation` extra for this command. The simulator uses the real encoder, API, SQLite store, and ranking code with two synthetic applications. The first run needs the same cached model files or network access as the server.

```sh
uv run --locked --no-dev --extra simulation tiny-rec simulate --seed 42
```

To use a local wheel, activate your Python 3.11 virtual environment, then install the wheel with the same extra.

```sh
uv pip install './dist/tiny_rec-0.1.0-py3-none-any.whl[simulation]'
tiny-rec simulate --seed 42
```

Open `runs/seed-42/report.html` in a browser. It displays the evaluation chart and links to the JSON results and the trained SQLite snapshot. Use `--output PATH` to write to a different directory and keep an earlier replay. You can inspect the exported database directly.

```sh
rec versions --db runs/seed-42/simulation.sqlite --app reader --surface read-next --revision 1
```

The report shows how well early observations predict each simulated app's outcome, then measures how the feed changes outcomes in later simulated visits. Results describe those fixtures. Catalog capacity, latency, and effects on real readers depend on your deployment.
