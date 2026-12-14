# Tiny Rec

Bring your own vectors and tell Tiny Rec what your users value. It returns an ordered list of IDs and uses feedback to personalize the next request, starting with the first user.

Your backend runs the embedding models and keeps the source content. Tiny Rec runs locally with SQLite. The service needs no model download, embedding API or GPU.

## Try it

From a checkout with [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.11, run a complete recommendation and feedback loop.

```sh
env -u TINY_REC_TOKEN uv run --locked python examples/first_feed.py
```

The [example](examples/first_feed.py) uses three-dimensional topic vectors and a temporary database. A reader picks gardening at signup and later saves a photo article. The next request has no signup hint. Here’s one possible result.

```text
Signed up for gardening
   Making compost for vegetable beds
   Photographing the night sky
Saved   Photographing the night sky
Next    Choosing a lens for portrait photography
```

## Simulations

Start ten small apps from a source checkout with one command.

```sh
uv run --locked python -m simulations
```

Open [Simulations](http://127.0.0.1:8765/), choose an app, and create a local account with a made-up name and password. Each app has its own accounts. Pick a few favorites to seed **For you**.

| App | Pick an interest | Search for | Rate an item |
| --- | --- | --- | --- |
| [Recipes](http://127.0.0.1:8765/#/recipes) | Italian | `chicken` | 1–5 stars |
| [Restaurants](http://127.0.0.1:8765/#/restaurants) | Mexican | `San Luis Potosí` | 0–2 overall |
| [Dev guides](http://127.0.0.1:8765/#/guides) | Version control | `git` | Not useful / Helpful |
| [Music](http://127.0.0.1:8765/#/music) | Jazz | `Miles` | Skip / Like |
| [Classic cars](http://127.0.0.1:8765/#/cars) | Japan | `Toyota` | Pass / Shortlist |
| [Art gallery](http://127.0.0.1:8765/#/art) | Painting | `oil` | Less like this / Favorite |
| [Boutique](http://127.0.0.1:8765/#/boutique) | Kitchen | `mug` | Pass / Want this |
| [Careers](http://127.0.0.1:8765/#/careers) | Computing | `software` | Not for me / Interested |
| [Web archive](http://127.0.0.1:8765/#/web) | Office | `office` | Skip / Useful |
| [Gift shop](http://127.0.0.1:8765/#/retail) | Decor | `heart` | Pass / Want this |

Open an item to see the personalization score it had when recommended. Spend time on the page or rate it, then search again. Change **Preferences** in the account menu to see what shifts for the same search.

**Activity** lets you revisit ratings and see which displayed picks qualify for learning. Each app can [train its first Vowpal Wabbit model](simulations/README.md#learning-from-displays) from new ratings and completed five-minute windows. You review and activate it separately.

For local research, add `--movielens` for films with half-star ratings. A separate news importer accepts licensed EB-NeRD files. See [setup, sources and scoring](simulations/README.md) for both options, the sampled catalogs, and which histories are synthetic. The first launch downloads source data. Keep the cache and account database under `.tiny-rec/simulations/` private.

## Use it in your app

1. [Start the server and define your actions](docs/api.md). Compute vectors in your app and publish items with `PUT /v1/documents/{id}`.
2. Call `POST /v1/recommend` with an authorized catalog, optional seed IDs or temporary query vectors. Render the returned IDs from your own catalog.
3. Report actual displays, actions and corrections with `POST /v1/events`. Keep the impression token to link a result to its outcome.

Each item can carry several named parts. Use one versioned `space_id` per compatible representation. A single space is enough to start.

| Input | Scoring | Example |
| --- | --- | --- |
| Dense vectors of any width | Cosine similarity | [Temporary photo query](examples/query_vectors.py) |
| Weighted term IDs | Sparse dot product | [Keyword search](examples/sparse_search.py) |
| Matrices of token or patch vectors | Sum of best matches per query row (MaxSim) | [Multivector search](examples/multivector_search.py) |
| Multiple independent spaces | Weighted scores over matching spaces | [Image, audio and text](examples/multimodal_feed.py) |

Run any example as a module from the checkout. These two commands demonstrate hybrid retrieval and an optional host-side text encoder.

```sh
uv run --locked python -m examples.hybrid_search
uv run --locked --group granite python -m examples.granite_embeddings
```

[IBM Granite Embedding](examples/granite_embeddings.py) is one way to produce dense text vectors. Only the optional example and Granite evaluations retrieve the pinned files on first use. The example prints a ready-to-publish JSON document.

The initial feed combines content, context, exploration and diversity. With real display and action events, [test which signals predict an outcome](docs/evaluation.md#test-retrieval-signals) and optionally [train a Vowpal Wabbit ranker](docs/operations.md#learn-which-signals-predict-an-action). Activation is manual. [Vector contract](docs/api.md#vector-spaces-and-queries) · [OpenAPI](src/tiny_rec/openapi.yaml) · [Upgrading from 0.1](docs/operations.md#upgrading-from-01)

## Check the results

```sh
uv run --locked --group eval python -m evals cases --gates evals/gates.json --output cases.json --plot cases.png
uv run --locked --group eval python -m evals hybrid --gates evals/hybrid-gates.json --output hybrid.json --plot hybrid.png
```

Use fresh output paths. The [checks](docs/evaluation.md) compare relevant, missing and mismatched interests and measure how well a shortlist preserves exhaustive results. To tell whether recommendations cause more saves, run a [controlled comparison](docs/evaluation.md#measure-incremental-outcomes).

For development, run `uv run --locked --group eval pytest -q`, `uvx ruff check src evals examples simulations tests`, `uvx ty check src evals examples simulations tests`, and `uv build`.
