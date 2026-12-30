# Simulations

From a source checkout, start the ten example hosts with Python 3.11–3.14 (or via Docker Compose without a local Python setup).

```sh
uv run --locked python -m simulations
# Or via Docker:
docker compose --profile demo up
```

Visit [127.0.0.1:8765](http://127.0.0.1:8765/). No separate Tiny Rec server, credentials, encoder, or frontend build is required. The command binds to loopback. Use fictitious credentials. This demo is for one local machine.

- Use **Sign out** under your name to create another profile. The same display name can be used in each app. Signing out leaves the account intact.
- Change **Preferences** to try different starting interests without erasing your activity. **New picks** requests a fresh slate. Tiny Rec explores, so identical preferences can still produce different orders.
- Open a recipe or rate a track, then return to **Discover**. A **Via** badge on a related recommendation names a connection such as a recipe tag, chef, artist or shared album. Open that card to see the same explanation beside its personalization score.
- To keep another independent database, run `uv run --locked python -m simulations --data .tiny-rec/another-demo --port 8766`. Cookies are shared across ports on the same host, so use a separate browser profile to run both at once.
- The first launch downloads the catalogs. [The loaders](sources.py) verify pinned archives by SHA-256. The museum API response is cached on first use. Recipe and boutique photos are cached at startup, and the gallery fetches images as you browse. A missing image falls back to an illustration. Once the catalog files are cached, ranking and search work offline. Keep the directory private. It holds the original files, local password hashes, sessions, choices and activity.
- Stop the process with Ctrl+C. Run the same command again to pick up the same profiles. The default path is `.tiny-rec/simulations/` relative to the checkout.

## Source data

[DummyJSON Recipes](https://dummyjson.com/docs/recipes) provides the [recipe catalog](https://dummyjson.com/recipes?limit=0), author IDs, images, instructions, ingredients, meal types, review counts and aggregate ratings. The pinned response contains 50 recipes. Each cuisine and meal type also gets one **fictional taster** who rates matching dishes five and four stars respectively. These synthetic histories are separate from the authors and never change the displayed source aggregates.

Rafael Ponce Medellín and Juan Gabriel González Serna, [Restaurant & Consumer data](https://doi.org/10.24432/C5DP41), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [archive](https://archive.ics.uci.edu/dataset/232/restaurant%2Bconsumer%2Bdata) has 130 named restaurants, 138 consumers and 1,161 ratings. We join all nine CSVs, clean city spellings and encoding, and calculate overall, food and service averages on the original 0–2 scale. Consumers have cuisine, budget, payment and rating histories. Only the overall rating becomes Tiny Rec feedback. We retain restaurants with missing fields and skip auxiliary listings without a catalog record. The hours and addresses are historical. Storefronts are original illustrations.

The other eight hosts use the following sources. Counts describe the snapshots tested here. The museum API can change over time.

| Host | Data and selection | Source activity |
| --- | --- | --- |
| Dev guides | 339 English [tldr-pages](https://github.com/tldr-pages/tldr/tree/b8ab61eca6f4074e771090f6878c5dd20fa29272) entries for common, Linux, macOS and Windows tools. We select up to 42 per tool category and display examples as text. | Fictional preferences by category and platform |
| Music | 3,503 [Chinook 1.4.5](https://github.com/lerocha/chinook-database/tree/v1.4.5) tracks with artists, albums and playlists. Metadata only. | Simulated invoices and line items for 59 customers |
| Classic cars | 398 [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg) rows with model year, origin, engine and weight. Missing horsepower stays unknown. | Fictional preferences by region and specifications |
| Art gallery | Up to 250 works from the first 500 [Cleveland Museum of Art](https://www.clevelandart.org/open-access-api) results. Only selected media with a web image and CC0 status qualify. | Fictional preferences by medium and era |
| Boutique | All 9 products from [Google Online Boutique 0.10.3](https://github.com/GoogleCloudPlatform/microservices-demo/tree/v0.10.3) with sample prices, categories and images. | Fictional preferences by category and price range |
| Careers | 100 occupations, five per selected group, adapted from the [O*NET 29.3 Database](https://www.onetcenter.org/database.html). We include core tasks and high-importance skills, knowledge and work activities. | Fictional preferences by field and skill |
| Web archive | 294 historical sections in [UCI Anonymous Microsoft Web Data](https://archive.ics.uci.edu/dataset/4/anonymous+microsoft+web+data). The host infers categories and lists co-visited sections. | 37,711 anonymous visitor records. Train and test IDs stay separate. No visit order is assumed. |
| Gift shop | 250 products by gross units ordered from the first 25,000 complete [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) invoice lines. We filter to product codes with positive unit prices, infer categories from descriptions and show median prices. | 907 customer histories in the sample. Cancellations count as negative units. |

The tldr-pages examples are adapted from the work of the tldr-pages contributors. The careers data is adapted from the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). O*NET® is a trademark of USDOL/ETA. USDOL/ETA has not approved, endorsed, or tested these modifications. The referenced tldr-pages, O*NET and UCI data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the linked projects for original files and terms. The source distribution includes code only. Keep downloads in your private cache.

### Optional research catalogs

The launcher only shows enabled collections. Both options can be combined. Use these datasets for authorized local research and keep their files and derived databases private.

- Run `uv run --locked python -m simulations --movielens` for [MovieLens Latest Small](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) from GroupLens Research. The host loads 9,742 movies, 100,836 ratings and 3,683 tags from 610 users, keeping timestamps. Try **Animation** and search for `Toy Story`. The source terms require permission for commercial use.
- For [EB-NeRD](https://recsys.eb.dk/) use your own extracted demo after registration and acceptance of [Ekstra Bladet’s license](https://recsys.eb.dk/assets/pdf/general_license_terms.pdf). Run `uv run --locked --with pyarrow python -m simulations --ebnerd /path/to/ebnerd_demo`. The directory must contain `articles.parquet`, `train/behaviors.parquet` and `train/history.parquet`. The adapter reads Danish articles for the 350 most clicked IDs, lets you choose sections, and retains in-view lists, clicks and reading history separately. It uses no validation or test labels. A listed article alone creates no positive feedback.

### Where the histories go

Imported profiles cannot sign in. For a collection without user-level histories, [the catalog adapter](catalogs.py) builds a fictional profile per preference option, with likes on matching items. Seed rating times describe import time. For [behavioral datasets](history.py), the host keeps individual source records in memory and adds a normalized, 64-dimensional signed hash of the audience to each item. This approximates shared interests with some collisions. No source orders, visits or clicks are recorded as new Tiny Rec impressions or ratings. New users start with their own choices and an empty **Activity** page.

## How ranking works

[The host](app.py) uses a private SQLite file and [the in-process Tiny Rec engine](recommender.py). Each simulation has its own app namespace. The browser gets its own account, display fields, impression tokens, personal feedback counts and the app’s model status. Local demo tables and the event ledger share a transaction. The simulations run from the checkout and call Tiny Rec's catalog, policy, recommendation and event operations directly in-process.

1. Preferences supply one temporary `content-v1` vector per checked option. After you open, read or rate an item, the host can also use `audience-v1` for shared audiences and `relations-v1` for paths through catalog entities. The default weights are 4 for content, 1 for audience and 2 for relationships. Only comparable signals enter each score. The host derives links from the cached catalogs, including skills, tools, tags and co-visited web sections. Personal activity stays in the event ledger.
2. Discovery requests up to 12 items, excluding explicit dislikes. Search matches all case- and accent-insensitive query terms against catalog fields. Full multiword commands such as `git log` narrow to an exact guide when available. Only matching IDs enter the ranking call. For catalogs larger than 144 items, search returns up to 48 personalized matches and shows the total. Both screens render the returned order and use the same surface, so opening a search result can change your home page.
3. **Personalization score** is Tiny Rec’s stored prior for that decision multiplied by 100 and rounded. It ranges from −100 to +100. Zero means no net evidence. This similarity signal does not predict a probability. The score is separate from community ratings. Diversity and exploration also affect order. Discover and search cards show a **Via** badge only for positive scores with a named positive graph contribution. The linked detail page keeps that decision’s score and explanation even after later feedback.
4. The browser reports a card display when at least 35% is in view, a separate open on the detail page, and a read after eight visible seconds. Opens and reads contribute 0.28 and 0.22 once per item per 24-hour evidence window. A display alone has no preference weight.
5. A rating replaces the implicit contribution until cleared. Recipe stars map to −1, −0.5, 0, 0.65 and 1. Restaurant ratings map to −1, 0 and 1. MovieLens uses half-star steps from 0.5 to 5, with 3 neutral. The other hosts use a pair of labeled buttons with weights −1 and +1. Clearing a rating restores any still-active implicit signal. In **Activity**, the score stays tied to the original decision and a rating edit is organic. No causal outcome is inferred.

## Learning from displays

Use the apps normally. Open **Activity** to see your counts and the app’s model status. The panel updates while decisions are pending. Each app learns independently from its own discovery and search results on the `discover` surface. Fresh catalogs and upgrades from policy revision 1 use revision 2. Apps already using a vector-only revision 2 publish the graph policy at revision 3 to preserve the original policy for pending feedback. Existing accounts keep their choices and history. Imported histories and old impressions supply no training examples.

A card counts once when it first becomes visible. A new positive rating from that card must still be positive five minutes later. This means 4–5 stars for recipes, 2 for restaurants, at least 3½ stars for movies or the positive button elsewhere. A clear or downgrade within the window can undo credit. A fully observed opportunity without a linked success can supply a negative. A pre-existing like or a new positive from Activity cannot earn credit. These counts describe associations with displayed picks. They cannot establish how many ratings a recommendation caused.

The [local monitor](training.py) checks for completed windows every 15 seconds while the server runs. It only covers saved ratings during observed uptime. Keep the server running through the end of the window. A restart or a gap longer than 45 seconds breaks continuity. Affected windows are left out. No coverage command is needed.

The first shared VW candidate trains automatically once an app has at least **20 usable decisions across 10 accounts**, with at least five positive and five negative examples. Multiple cards on a page can contribute examples to one decision. Only the latest 20 usable decisions per account enter training. A single account can change its recommendations immediately through preferences and feedback. It cannot train the shared model alone.

### Review a candidate

The candidate stays inactive until you promote it. From the checkout, replace `recipes` with the app ID from the URL.

```sh
DB=.tiny-rec/simulations/simulations.sqlite
APP=recipes
REVISION=$(uv run --locked python -c '
import sqlite3, sys
from simulations.recommender import active_revision
print(active_revision(sqlite3.connect(sys.argv[1]), sys.argv[2]))
' "$DB" "$APP")
uv run --locked tiny-rec versions --model vw --db "$DB" --app "$APP" --surface discover --revision "$REVISION"
```

Use the candidate’s `as_of` timestamp for `CUT`. Once there are later completed windows, set `END` to a later cutoff and compare the model with the fixed weights and individual signals.

```sh
uv run --locked --group eval python -m evals signals --db "$DB" --app "$APP" \
  --surface discover --revision "$REVISION" --train-end "$CUT" --as-of "$END"
```

The host never replaces the first candidate automatically. To fit another version, use `tiny-rec train` with the same scope, `--model vw` and `--vw-mode signals`. See [held-out checks](../docs/evaluation.md#test-retrieval-signals) and [manual promotion and rollback](../docs/operations.md#train-and-activate-a-model). Keep the default ranking until you have enough independent evidence to justify a change.

## Development

Run `uv run --locked pytest -q tests/test_simulations.py tests/test_catalogs.py` for offline integration tests with made-up inputs. To extend the suite, construct a [Dataset](data.py), register the loader in [sources.py](sources.py), and add [onboarding copy and controls](static/catalogs.js) and [illustrations](static/posters.js). Use a fresh data directory for changed feature layouts or policies.
