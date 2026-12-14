# Simulations

From a source checkout, start the ten example hosts with Python 3.11.

```sh
uv run --locked python -m simulations
```

Visit [127.0.0.1:8765](http://127.0.0.1:8765/). No separate Tiny Rec server, credentials, encoder, or frontend build is required. The command binds to loopback. Use fictitious credentials. This demo is for one local machine.

- Use **Sign out** under your name to create another profile. The same display name can be used in each app. Signing out leaves the account intact.
- Change **Preferences** to try different starting interests without erasing your activity. **New picks** requests a fresh slate. Tiny Rec explores, so identical preferences can still produce different orders.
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

[The host](app.py) uses a private SQLite file and [the in-process Tiny Rec engine](recommender.py). Each simulation has its own app namespace. The browser only gets its own account, display fields and impression tokens. Local demo tables and the event ledger share a transaction. The public Tiny Rec API and wheel stay unchanged.

1. The host builds dense item vectors from catalog attributes and a smaller component for shared raters or audiences. Preferences supply one temporary unit vector per checked option on each request.
2. Discovery requests up to 12 items, excluding explicit dislikes. Search matches all case- and accent-insensitive query terms against catalog fields. Full multiword commands such as `git log` narrow to an exact guide when available. Only matching IDs enter the ranking call. For catalogs larger than 144 items, search returns up to 48 personalized matches and shows the total. Both screens render the returned order and use the same surface, so opening a search result can change your home page.
3. **Personalization score** is Tiny Rec’s stored content prior for that decision multiplied by 100 and rounded. It ranges from −100 to +100. Zero means no net evidence. This similarity signal does not predict a probability. The score is separate from community ratings. Diversity and exploration also affect order.
4. The browser reports a card display when at least 35% is in view, a separate open on the detail page, and a read after eight visible seconds. Opens and reads contribute 0.28 and 0.22 once per item per 24-hour evidence window. A display alone has no preference weight.
5. A rating replaces the implicit contribution until cleared. Recipe stars map to −1, −0.5, 0, 0.65 and 1. Restaurant ratings map to −1, 0 and 1. MovieLens uses half-star steps from 0.5 to 5, with 3 neutral. The other hosts use a pair of labeled buttons with weights −1 and +1. Clearing a rating restores any still-active implicit signal. In **Activity**, the score stays tied to the original decision and a rating edit is organic. No causal outcome is inferred.

Run `uv run --locked pytest -q tests/test_simulations.py tests/test_catalogs.py` for offline integration tests with made-up inputs. To extend the suite, construct a [Dataset](data.py), register the loader in [sources.py](sources.py), and add [onboarding copy and controls](static/catalogs.js) and [illustrations](static/posters.js). Use a fresh data directory for changed feature layouts or policies.
