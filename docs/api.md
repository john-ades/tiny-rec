# API setup and usage

Tiny Rec serves trusted application backends. The bearer token selects the app namespace. Within that app, your backend supplies a stable user or guest ID, decides which documents the actor may see, and renders the returned IDs from its own catalog. A **surface** names a feed such as `home` or `related-articles`. Each surface has a versioned policy mapping your action names to their meaning.

## Start the service

From a checkout, use uv with Python 3.11 (or build the repository `Dockerfile` to run inside an isolated Python 3.11 container). The installed service starts offline. Your backend supplies vectors for each item. For existing 0.1 deployments, read the [upgrade notes](operations.md#upgrading-from-01) before starting 1.0.

```sh
uv sync --locked --no-dev --python 3.11
mkdir -p .tiny-rec
(umask 077
cat > .tiny-rec/guide-credentials.json <<'JSON'
{
  "local-demo-token": {"app": "demo", "scopes": ["catalog", "policy", "recommend", "events"]},
  "local-outcome-token": {"app": "demo", "scopes": ["events", "outcomes"]}
}
JSON
)
uv run --locked --no-dev tiny-rec serve \
  --credentials .tiny-rec/guide-credentials.json --db .tiny-rec/quickstart.sqlite
```

You can also pass the credential map as JSON in `TINY_REC_CREDENTIALS`. An explicit `--credentials FILE` takes precedence. Use the literal tokens above for the loopback demo. For your application, generate private tokens for its backend processes and grant each one the scopes it uses. The client sends `Authorization: Bearer TOKEN` on each v1 request.

The defaults for `serve` are `--host 127.0.0.1`, `--port 8000`, and `--db .tiny-rec/service.sqlite` relative to the working directory. Tiny Rec creates the database and its parent directory on startup. The standalone README demo uses a temporary database. To run it against this server, use `TINY_REC_TOKEN=local-demo-token uv run --locked python examples/first_feed.py` in a second terminal. This writes demo data to your server. On a running server, the API explorer and the machine-readable schema are available directly. [Interactive docs](http://127.0.0.1:8000/docs) · [OpenAPI JSON](http://127.0.0.1:8000/openapi.json).

| Operation | Scope | Purpose |
| --- | --- | --- |
| `PUT /v1/surfaces/{surface}/policy` | `policy` | Publish a complete action policy |
| `PUT /v1/documents/{document_id}` | `catalog` | Publish or replace a document |
| `POST /v1/recommend` | `recommend` | Request an ordered feed |
| `POST /v1/events` | `events` | Deliver exposure, feedback, or outcomes. Outcome rows also need `outcomes`. |
| `DELETE /v1/documents/{document_id}?revision=N` | `catalog` | Withdraw a document |

## Publish a policy and document

The following shell examples use `curl` and `jq` in one terminal and work with the server from either setup. A Python example covers the same integration flow. [Runnable Python example](../examples/first_feed.py).

```sh
API=http://127.0.0.1:8000/v1
TINY_REC_TOKEN=local-demo-token
RUN_ID=$(uv run --locked --no-dev python -c 'import uuid; print(uuid.uuid4().hex)')
DOC="seedlings-$RUN_ID"

api() {
  curl --silent --show-error --fail-with-body \
    -H "Authorization: Bearer $TINY_REC_TOKEN" \
    -H 'Content-Type: application/json' "$@"
}
```

Publish the `reading-guide` policy at revision 1. An `opened` observation contributes once per evidence window. A `bookmark` is reversible state. Setting it to `true` records the preference and `false` undoes it. Here a bookmark within a day is the outcome the app would like to predict. An empty `actions` object also supports a feed before you start sending feedback.

```sh
api -X PUT "$API/surfaces/reading-guide/policy" --data-binary '{
  "revision": 1,
  "actions": {
    "opened":   {"kind": "observation", "reducer": "presence", "weight": 0.05},
    "bookmark": {"kind": "state", "key": "saved", "weight": 0.8}
  },
  "objective": {"action": "bookmark", "window_seconds": 86400}
}'
```

A state objective tracks the Boolean value across every action that writes the same key. For a rating scale, set `"positive_weight_only": true` inside `objective` to count only a held value written by a positive-weight action. A neutral rating, a dislike or a clear revokes it. Each event keeps the weight from its own policy revision. This option changes the training and evaluation target without changing signed preference weights. It defaults to false and can only be enabled for state objectives.

Publish a document using your host's ID and one or more named vector parts. Each successful write returns `{"revision":1}` once all parts are available for serving. The example marks this article `restricted`, the default visibility.

```sh
api -X PUT "$API/documents/$DOC" --data-binary '{
  "revision": 1,
  "visibility": "restricted",
  "parts": [
    {"name": "title", "type": "dense", "space_id": "topics-v1", "vector": [1, 0, 0]},
    {"name": "terms", "type": "sparse", "space_id": "terms-v1", "indices": [5, 9001], "values": [0.4, 2.1]}
  ]
}'
```

Send the complete resource on each policy or document update. Retry an identical write at the same revision. For changed content, choose a higher revision. Keep the source documents, model versions and original request bodies in your app. Tiny Rec stores searchable vectors, their layout, metadata, visibility and revision evidence. Retry with the original input, including the order of parts and coordinates. Normalization does not change the fingerprint.

## Vector spaces and queries

An app's first successful publication registers each `space_id` with its representation and, where applicable, its width. This registration survives withdrawal and restart. There is no separate setup call. Reusing a space for an incompatible representation or width returns HTTP 400 and leaves the previous revision intact.

Choose a distinct ID for each incompatible model, revision, tokenizer, vocabulary or pooling scheme. An image and a caption can share an ID if their encoders align them in the same space. Equal dimensions alone tell you nothing about alignment. Tiny Rec relies on your IDs.

| Type | Fields in each part | Contract |
| --- | --- | --- |
| `dense` (default) | `vector` | One nonzero row of finite numbers. The server L2-normalizes it for cosine scoring. |
| `sparse` | `indices`, `values` | Unique integer IDs from 0 through 2⁶³−1, with equally many finite float32 weights. At least one stored weight must be nonzero. Order is arbitrary. |
| `multivector` | `vectors` | A nonempty array of nonzero dense rows of the same width. The row count may vary by item and query. Each row is L2-normalized. |

Each document part requires `name` and `space_id`. Use several dense parts for independently searchable sections or a single multivector matrix for token-level matching. The host supplies sparse term weights for both sides, including any IDF, length normalization or SPLADE preprocessing. For asymmetric encoders, supply the appropriate query-side output through `seed_vectors`. Build separate spaces if document-to-document feedback would be inappropriate.

A recommendation can include temporary positive examples from any registered space. The shape is the same as document parts, with `name` optional. For example, add this field to a request using the document above.

```json
{
  "seed_vectors": [
    {"space_id": "topics-v1", "vector": [0.95, 0.05, 0]},
    {"type": "sparse", "space_id": "terms-v1", "indices": [9001], "values": [1]}
  ]
}
```

These examples combine with authorized seed IDs and signed historical feedback. They grant no access and do not mutate the profile. A retry must include the same vectors. Only their fingerprint and derived decision evidence persist. Avoid copying sensitive content into metadata, context or logs.

### Combining retrieval methods

The first successful publication of a new app and surface sets its default to dense-first. Any initial revision number works. Pre-upgrade surfaces keep equal weighting when options are omitted, including on later revisions. Each policy is a complete replacement.

| Optional feed setting | Behavior |
|---|---|
| `dense_first: true` | Use dense evidence whenever at least one authorized reference and eligible item share a dense space. |
| `dense_first: false` | Blend all comparable spaces equally and disable automated updates. |
| `adaptive: false` | Keep the configured retrieval behavior without automatic learning. |
| `adaptive: true` | Opt an existing surface into dense-first learning with a nonzero objective. A host experiment, explicit weights or `dense_first: false` take precedence. |
| `space_weights` | Override the defaults and select a fixed set of spaces. |

A comparable dense score of zero or a negative preference still counts. The initial ranking averages the comparable dense spaces. Other items remain eligible with zero embedding contribution. If there is no dense comparison anywhere in the authorized request, use the existing blend for the entire request. Unseeded readers without preferences keep the cold-start selector. Context, recent exposure, discovery and diversity still apply.

On eligible new surfaces a nonzero objective enables [automatic learning](operations.md#automatic-dense-first-learning). Alternative scores are recorded privately after selection. During a validated trial or after adoption, VW can retrieve additional candidates from admitted spaces and reorder the pool. The public response stays the same. [Freeze learning](operations.md#freeze-resume-and-rollback) to pin the active version.

Set `feed` in a surface policy to override retrieval. A supplied map selects exactly those spaces, with strictly positive relative weights. Publishing the policy before the corresponding documents is supported. Only registered spaces can be used for query vectors.

```json
{
  "revision": 1,
  "actions": {},
  "feed": {
    "space_weights": {"topics-v1": 2, "terms-v1": 1, "passages-v1": 1},
    "retrieval_mode": "cascade"
  }
}
```

- Dense retrieval uses cosine. Sparse retrieval sums products of overlapping coordinates without normalizing the supplied weights. MaxSim finds the highest cosine for each query row across a document matrix and sums those maxima. Several parts in one space compete by best matching part per reference.
- Positive similarities contribute evidence. Sparse scores use `x / (1 + x)` for positive x. MaxSim is divided by query row count. Within each space the prior combines the strongest positive contribution (60%), the weighted sum divided by at least one unit of positive weight (40%), and the strongest negative contribution. A negative action reduces affinity to similar items.
- The weighted mean uses only comparable spaces per candidate. A comparable zero counts. An absent space does not dilute the mean. With no match the embedding contribution is zero and the item stays eligible. Apply context and recent-exposure adjustments once.
- In `cascade` mode the shortlist combines the best `max(64, limit)` items from each dense and sparse signal with the preliminary combined order, including diversity and discovery reservations. MaxSim reranks the union. Items with only multivector evidence get direct scoring. With only multivector queries the service scores every comparable eligible item.
- In `exact` mode every eligible item receives every comparable score. In both modes the final pool for slot selection contains at most `max(64, limit)` candidates. Exact retrieval still allows exploration, diversity and learned ranking. It does not guarantee a deterministic top-K response.

Run `uv run --locked python -m examples.hybrid_search` from the checkout for a complete [hybrid example](../examples/hybrid_search.py). For real text, the [optional IBM Granite encoder](../examples/granite_embeddings.py) runs in the host. It uses the original pinned multilingual 97M revision, CLS pooling, L2 normalization and 512-token truncation. Its `space_id` includes the revision and preprocessing. The core package has no encoder hook.

## Request a feed

Use `{"mode":"public"}` for all public documents in the app. Use `allowlist` to supply the exact IDs your backend currently authorizes for this actor, including restricted documents. Tiny Rec removes withdrawn documents and active hides from that scope. An empty allowlist yields an empty feed.

```sh
REQUEST=$(jq -n --arg id "$RUN_ID" --arg doc "$DOC" '{
  request_id: $id, actor: {kind: "user", id: "reader-7"},
  surface: "reading-guide", limit: 1,
  eligibility: {mode: "allowlist", document_ids: [$doc]}
}')
FEED=$(api -X POST "$API/recommend" --data-binary "$REQUEST")
printf '%s\n' "$FEED" | jq .
```

The response contains up to `limit` items (`1` through `1000`), best first. Request JSON bodies default to a 16 MiB limit. Render the document for each returned ID. Retain the decision's policy revision and each displayed item's impression token so later feedback can be attributed to the correct decision. IDs, tokens, and revision numbers below illustrate the response shape.

```json
{
  "decision_id": "decision-example",
  "policy_revision": 1,
  "profile_revision": 0,
  "items": [{"document_id": "seedlings-example", "document_revision": 1, "impression_token": "token-example"}]
}
```

An actor may have `kind` set to `user` or `guest`. For first-visit personalization, send `seed_document_ids` with the request or record a signup choice as a state event. A public topic card can supply interest even when the allowlist contains only articles. Optional `context` fields can match document metadata through rules in the policy. To read your latest feedback, use the event response's `profile_revision` as `min_profile_revision` on the next recommendation. [Recommendation request schema](../src/tiny_rec/openapi.yaml).

## Report exposure and feedback

Send `$visible` when a card actually appears. Send `opened` when the reader opens it. A feed response alone establishes an assignment. This example represents a reader who saw and opened the first article. It uses the actual item token and policy revision from `FEED`. Keep the generated `BATCH` intact for retries.

```sh
AT=$(uv run --locked --no-dev python -c 'from datetime import UTC, datetime; print(datetime.now(UTC).isoformat())')
BATCH=$(jq -n --arg at "$AT" --arg id "$RUN_ID" --argjson feed "$FEED" '
  $feed.items[0] as $item |
  {document_id: $item.document_id, impression_token: $item.impression_token,
   occurred_at: $at} as $common |
  {actor: {kind: "user", id: "reader-7"}, surface: "reading-guide",
   policy_revision: $feed.policy_revision, events: [
     ($common + {event_id: ($id + "-seen"), action: "$visible"}),
     ($common + {event_id: ($id + "-open"), action: "opened", visit_id: ($id + "-visit")})
   ]}')
api -X POST "$API/events" --data-binary "$BATCH" | jq .
```

A successful batch returns a `profile_revision` and one result per event in input order. Inspect every row, including when HTTP returns 200. An example response follows.

```json
{
  "profile_revision": 1,
  "results": [
    {"event_id": "example-seen", "status": "accepted"},
    {"event_id": "example-open", "status": "accepted"}
  ]
}
```

| Row status | What the host should do |
| --- | --- |
| `accepted` | Mark the event delivered. |
| `duplicate` | An identical event was already recorded. Mark delivery complete. |
| `ignored` | Inspect `code`. Examples include an unmapped action or a state revision that a newer one superseded. |
| `rejected` | Inspect `code` and correct the affected row. Valid siblings were processed. |

Use timestamps with a timezone and fractional seconds. Token-linked activity before the decision is rejected as `invalid_attribution`. A linked action at the exact display timestamp can receive credit. For organic activity, omit the impression token. For card activity, the token must match the app, actor, surface, document, and decision's policy revision. Use a stable `visit_id` to connect observations from the same visit. A delivered event ID identifies an immutable payload within its app.

A state event such as `bookmark` needs a Boolean `value` and a `state_revision`. To undo the bookmark, send a new event ID, `false`, and a higher revision for that actor, document, and state key. For a backend-confirmed outcome such as a completed import, map the action as `{"kind":"outcome","weight":1}`. Deliver it with a token holding the `events` and `outcomes` scopes, an `occurrence_id`, an `occurrence_revision`, and `status` set to `confirmed`. A retraction uses the same occurrence ID, a higher revision, and `retracted`.

## Withdraw a document

Withdraw the example article at revision 2. The response is `{"revision":2}`. Repeating the deletion is safe. The stored withdrawal prevents an older document update from restoring the article.

```sh
api -X DELETE "$API/documents/$DOC?revision=2"
```

## Handle request errors and retries

Request errors have a JSON `code` and `message`. For a lost response, retry the original write, recommendation, or event batch with its original IDs and payload. Start a new recommendation with a fresh `request_id`.

| HTTP | Example code | How to respond |
| --- | --- | --- |
| 400 | `invalid_request` | Correct the body. An invalid event batch schema fails before any rows are written. |
| 401 / 403 | `unauthenticated` / `forbidden` | Check the bearer token and its operation scopes. A missing `outcomes` scope on an otherwise authorized event batch is a row-level rejection. |
| 404 | `unknown_surface` | Publish the policy under the same app and surface. |
| 409 | `revision_conflict` / `unknown_policy_revision` | Reconcile the resource revision or send the policy revision pinned to the decision. |
| 409 | `idempotency_conflict` / `decision_superseded` | Changed request inputs need a new ID. A matching retry returns its original feed for up to 24 hours while its items keep their eligibility and revisions. Request a fresh decision after expiry, withdrawal, or supersession. |
| 400 | `vectors_required` / `invalid_vector` / `incompatible_space` | Encode in the host, fix the values or use a registered compatible query space. |
| 503 | `profile_watermark_unavailable` | Retry after the requested profile revision becomes available. |

For the full wire format, use the contract served by the running installation. For decision inspection and model management, use the local CLI. [OpenAPI contract](../src/tiny_rec/openapi.yaml) · [Operations guide](operations.md).

## Diversity and discovery

An optional `feed` object in a surface policy controls selection. These are the defaults even for policies written before the upgrade. Existing idempotent requests still replay their original eligible response. Use a new policy revision to change settings.

```json
{
  "revision": 2,
  "actions": {
    "open": {"kind": "observation", "reducer": "presence", "weight": 0.1},
    "save": {"kind": "state", "key": "saved", "weight": 1}
  },
  "objective": {"action": "save", "window_seconds": 86400},
  "feed": {
    "diverse": true, "strict": false, "prefer_unseen": true,
    "cluster_field": "cluster", "similarity": 0.9,
    "interest_similarity": 0.8, "exploration": 0.2,
    "recent_seconds": 604800, "fresh_seconds": 604800
  }
}
```

- Each nonempty string at the configured metadata field is an explicit group. Other documents compare normalized representatives within shared active spaces. Use the mean dense row, pooled multivector rows or summed sparse coordinates, then normalize and weight shared comparisons. Unrelated spaces have unknown similarity. In ID order, a document joins the closest existing inferred representative above the inclusive cosine threshold, or starts a new group. A cancelling mean uses the first row. Explicit and inferred groups have separate namespaces. Assign every variant a consistent group when exact deduplication matters.
- Clusters are computed after authorization and hides. Membership can change across eligible sets and catalog revisions. The server stores a compressed snapshot of IDs, revisions, groups and first publication times per distinct eligible inventory. Inferred grouping has worst-case quadratic cost on a new inventory. Large catalogs and highly variable allowlists benefit from host groups.
- The default selector covers distinct clusters first. It avoids adjacent repeats and near-duplicate pairs when possible. When distinct inventory runs out it fills remaining slots from the least-used remaining clusters. Use `strict: true` for a hard one-item-per-group cap even if it shortens the list. The cap applies to clusters, not every pair across cluster boundaries. Disable `diverse` only with `strict: false`.
- Within feasible choices the selector prefers items the reader has neither seen, interacted with nor supplied as examples. It falls back to unshown items first. To exclude a seed entirely, leave it out of the allowlist. Recent exposure also lowers the prior by 0.35. Set `prefer_unseen: false` to remove these preferences. A new revision of an existing ID retains its history. The freshness clock uses first publication to this service. Older documents with no such timestamp have unknown age.
- For discovery, `exploration` sets a target share rounded to the nearest slot, halves up. The selector leads with familiar interests while there is room. It tries a new item outside those interests when matches run out or the remaining slots are needed to meet the target. Availability can limit the mix. Zero turns off these topic preferences.
- Without a trained model, each choice takes the highest content score 85% of the time and samples uniformly from the allowed choices 15% of the time. Ties inherit a request-specific shuffle. An activated Vowpal Wabbit (VW) policy replaces that draw. Both paths record the probability of the actual choice, conditional on the shortlist and earlier picks.
- Send `history_complete: true` in a recommendation request only if the actor's prior app-wide display history is complete. The selector can use recorded history either way. The evaluator distinguishes absence from logs from verified unseen status. Report actual displays with `$visible`. Use a stable actor identity across surfaces within an app.
- For opt-in randomized controls, see [Evaluation guide](evaluation.md#measure-incremental-outcomes). Controls can intentionally bypass the treatment's diversity and novelty rules. Every arm retains authorization, hides, withdrawal and retry checks.

The external response schema is unchanged. The local `inspect` command exposes decision details. Treat its output and SQLite backups as sensitive because they include document identifiers and behavior history.
