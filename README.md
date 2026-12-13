# Tiny Rec

Tiny Rec gives your application a personalized document feed over HTTP. Your backend publishes documents, defines what actions like an open or a bookmark mean, and tells Tiny Rec which documents each reader can see. Tiny Rec returns ordered document IDs and a token for recording feedback on each item.

The service runs on a CPU and stores its catalog, decisions, and events in SQLite. It uses IBM Granite embeddings to find candidates and a Vowpal Wabbit contextual bandit to select each feed position. A signup choice or a seed document can personalize the first request. As visits accumulate, you can train an app-specific scorer for the outcome you care about.

## Get your first feed

From the repository root, install the locked dependencies with uv and start the local service. Tiny Rec uses Python 3.11. The first startup downloads the pinned Granite tokenizer and ONNX model from Hugging Face. Later starts can use the same cache offline. [Install uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv sync --locked --no-dev --python 3.11
TINY_REC_CREDENTIALS='{"local-demo-token":{"app":"demo","scopes":["catalog","policy","recommend","events"]}}' \
  uv run --locked --no-dev tiny-rec serve --db .tiny-rec/quickstart.sqlite
```

Leave the server running. From a second terminal in the same checkout, run the example with the local demo token.

```sh
TINY_REC_TOKEN=local-demo-token uv run --locked --no-dev python examples/first_feed.py
```

The example publishes three documents, records a gardening signup choice, and asks for two articles. It prints the ranked IDs and the title of the first card, then records that the card was displayed. You should see `Feedback: accepted`. Run it again to try a fresh reader against the same catalog. [First-feed example](examples/first_feed.py).

The server listens at `127.0.0.1:8000`. The quickstart uses its own database. If you start the server at a different address, set `TINY_REC_URL` to its base URL when running the example. To try the API interactively, open the local API explorer and use **Authorize** to enter the demo token. [Interactive API](http://127.0.0.1:8000/docs).

## Integrate with your backend

Use `POST /v1/recommend` for both feeds and reranking. Use `public` for the public catalog or `allowlist` for specific authorized documents. Send actual views, actions and corrections to `POST /v1/events`. Personalization starts immediately. Training and activating a shared model are separate, manual steps.

| Task | Where to start |
| --- | --- |
| Configure credentials, publish a catalog and policy, request a feed, and deliver events | [API setup and usage](docs/api.md) |
| Look up request fields, response types, and error codes | [OpenAPI contract](src/tiny_rec/openapi.yaml) |
| Inspect a decision, train, activate or roll back a model | [Operations guide](docs/operations.md) |

## Development

Run the tests and build the package with uv.

```sh
uv run --locked pytest -q
uv build
```
