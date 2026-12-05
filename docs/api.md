# API setup and usage

Tiny Rec serves trusted application backends. The bearer token selects the app namespace. Within that app, your backend supplies a stable user or guest ID, decides which documents the actor may see, and renders the returned IDs from its own catalog. A **surface** names a feed such as `home` or `related-articles`. Each surface has a versioned policy mapping your action names to their meaning.

## Start the service

From a checkout, use uv with Python 3.11. The first startup needs network access to download the pinned IBM Granite 97M tokenizer and ONNX model into the Hugging Face cache. Keeping that cache allows subsequent starts offline. Inference runs on the CPU.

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

The defaults for `serve` are `--host 127.0.0.1`, `--port 8000`, and `--db .tiny-rec/service.sqlite` relative to the working directory. Tiny Rec creates the database and its parent directory on startup. The example selects the same quickstart database as the README. On a running server, the API explorer and the machine-readable schema are available directly. [Interactive docs](http://127.0.0.1:8000/docs) · [OpenAPI JSON](http://127.0.0.1:8000/openapi.json).

| Operation | Scope | Purpose |
| --- | --- | --- |
| `PUT /v1/surfaces/{surface}/policy` | `policy` | Publish a complete action policy |
| `PUT /v1/documents/{document_id}` | `catalog` | Publish or replace a document |
| `POST /v1/recommend` | `recommend` | Request an ordered feed |
| `POST /v1/events` | `events` | Deliver exposure, feedback, or outcomes. Outcome rows also need `outcomes`. |
| `DELETE /v1/documents/{document_id}?revision=N` | `catalog` | Withdraw a document |

## Publish a policy and document

The following shell examples use `curl` and `jq` in one terminal and work with the server from either setup. A Python standard-library example covers the same integration flow. [Runnable Python example](../examples/first_feed.py).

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

Publish a document using your host's ID and one or more named text parts. Each successful write returns `{"revision":1}` once all parts are available for serving. The example marks this article `restricted`, the default visibility.

```sh
api -X PUT "$API/documents/$DOC" --data-binary '{
  "revision": 1,
  "visibility": "restricted",
  "parts": [
    {"name": "title", "text": "Caring for tomato seedlings"},
    {"name": "intro", "text": "When to water and transplant young tomato plants."}
  ]
}'
```

Send the complete resource on each policy or document update. Retry an identical write at the same revision. For changed content, choose a higher revision. A document part can also carry a finite nonzero 384-dimensional vector with the encoder's matching `space_id`. [Part schemas and policy options](../src/tiny_rec/openapi.yaml).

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

The response contains up to `limit` items, best first. Render the document for each returned ID. Retain the decision's policy revision and each displayed item's impression token so later feedback can be attributed to the correct decision. IDs, tokens, and revision numbers below illustrate the response shape.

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
BATCH=$(jq -n --arg id "$RUN_ID" --argjson feed "$FEED" '
  $feed.items[0] as $item |
  {document_id: $item.document_id, impression_token: $item.impression_token,
   occurred_at: (now | todateiso8601)} as $common |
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

For organic activity, omit the impression token. For card activity, the token must match the app, actor, surface, document, and decision's policy revision. Use a stable `visit_id` to connect observations from the same visit. A delivered event ID identifies an immutable payload within its app.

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
| 503 | `encoder_unavailable` / `profile_watermark_unavailable` | Retry the same payload after the encoder or the requested profile revision becomes available. |

For the full wire format, use the contract served by the running installation. For decision inspection and model management, use the local CLI. [OpenAPI contract](../src/tiny_rec/openapi.yaml) · [Operations guide](operations.md).
