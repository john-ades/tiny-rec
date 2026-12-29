# API setup and usage

Tiny Rec serves trusted application backends over an HTTP JSON contract ([`openapi.yaml`](../src/tiny_rec/openapi.yaml)) or an equivalent in-process Python API ([`architecture.md`](architecture.md#5-embedded-in-process-python-api)).

The bearer credential selects the isolated **`app` namespace** for every document, edge, space, policy, actor profile, impression token, and event ID. Within that namespace, your backend authenticates end users, determines which documents an actor is currently permitted to see, generates vector representations and catalog relationships, and renders the returned document IDs from its own primary database. A **surface** names a distinct recommendation placement such as `home`, `search`, or `related-articles`, governed by a versioned policy mapping your application's action names to formal feedback semantics.

---

## Start the service

From a source checkout, use [`uv`](https://docs.astral.sh/uv/) with **Python 3.11** (or build the repository [`Dockerfile`](../Dockerfile) to run inside an isolated Python 3.11 container on any host). The installed service starts completely offline and requires no model downloads, external APIs, or GPUs. For existing `0.1` deployments, read [Upgrading from 0.1](operations.md#upgrading-from-01) before opening an older database file with `1.0`.

```sh
uv sync --locked --no-dev --python 3.11
mkdir -p .tiny-rec
(umask 077
cat > .tiny-rec/guide-credentials.json <<'JSON'
{
  "local-demo-token": {
    "app": "demo",
    "scopes": ["catalog", "policy", "recommend", "events"]
  },
  "local-outcome-token": {
    "app": "demo",
    "scopes": ["events", "outcomes"]
  },
  "local-erasure-token": {
    "app": "demo",
    "scopes": ["profiles"]
  }
}
JSON
)
uv run --locked --no-dev tiny-rec serve \
  --credentials .tiny-rec/guide-credentials.json \
  --db .tiny-rec/quickstart.sqlite \
  --host 127.0.0.1 \
  --port 8000
```

### Credentials, Scopes & Transport Limits

Credentials may be supplied via `--credentials FILE` or as a JSON string in the `TINY_REC_CREDENTIALS` environment variable (`--credentials` takes precedence). Startup strictly validates the credential table and exits with code `2` on malformed entries:

- Each key must be a non-empty string containing **no whitespace** (`Authorization: Bearer <token>`).
- Each value must specify a non-empty string `"app"` and a list of `"scopes"` drawn from the six valid scopes below. Existing credentials keep their permissions. Only a backend that deletes profiles needs the optional `profiles` scope.
- Multiple tokens may map to the same `"app"` with different least-privilege scopes (for example, separating catalog publishers, frontend feed servers, and backend order/outcome webhooks).
- **Horizontal Sharding Boundary**: Because every SQLite table, embedding space, actor profile, and model registry entry is strictly partitioned by `"app"` with zero cross-app state, multi-tenant platforms can shard `"app"` namespaces horizontally across any number of independent `tiny-rec serve` nodes behind a stateless L7 HTTP proxy without changing a single request payload; see [Horizontal & Multi-Core Scaling Architecture](architecture.md#6-horizontal--multi-core-scaling-architecture).
- Request bodies are streamed and capped at **16 MiB** (`16,777,216` bytes) by default (`max_body_bytes` in `create_app`), and all JSON numbers must be finite IEEE-754 values (`NaN` and `Infinity` are rejected with HTTP `400 invalid_json`).

| HTTP Endpoint | Required Scope | Summary |
| --- | --- | --- |
| `PUT /v1/surfaces/{surface}/policy` | `policy` | Publish or update a complete surface policy revision |
| `PUT /v1/documents/{document_id}` | `catalog` | Publish or replace a catalog document and its parts |
| `POST /v1/edges` | `catalog` | Write or withdraw graph edges independently of document parts |
| `DELETE /v1/documents/{document_id}?revision=N` | `catalog` | Commit a monotonic withdrawal tombstone |
| `POST /v1/recommend` | `recommend` | Select an ordered list of eligible document IDs and mint impression tokens |
| `POST /v1/events` | `events` (+ `outcomes` for outcome rows) | Ingest `$visible` exposures, observations, reversible states, and confirmed outcomes |
| `DELETE /v1/profiles?kind={user\|guest}&id={id}` | `profiles` | [Erase one actor across all surfaces in this app](#delete-an-actor-profile) |

When running locally, interactive Swagger UI docs are served at `http://127.0.0.1:8000/docs` and the raw OpenAPI 3.1 schema is served at `http://127.0.0.1:8000/openapi.json`. To run the standalone quickstart script against this running server instead of an ephemeral database, execute `TINY_REC_TOKEN=local-demo-token uv run --locked python examples/first_feed.py` in a second terminal.

---

## Publish a policy and document

The shell walkthrough below uses `curl` and `jq` against the local server started above (see [`examples/first_feed.py`](../examples/first_feed.py) for an async Python `httpx` equivalent).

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

### 1. Surface Policy (`PUT /v1/surfaces/{surface}/policy`)

Every policy write is an **atomic, complete replacement** at a monotonically increasing integer `revision` ($1 \le \text{revision} \le 2^{63}-1$). Replaying the current revision with byte-equivalent JSON is idempotent (`200 OK`); reusing an existing or lower revision with changed content returns `409 revision_conflict`. Previously issued recommendations remain pinned to the policy revision active when they were served so late feedback is always interpreted under its original rules.

```sh
api -X PUT "$API/surfaces/reading-guide/policy" --data-binary '{
  "revision": 1,
  "actions": {
    "opened":   {"kind": "observation", "reducer": "presence", "weight": 0.05},
    "dwell_s":  {"kind": "observation", "reducer": "maximum", "saturates_at": 60, "weight": 0.15},
    "bookmark": {"kind": "state", "key": "saved", "weight": 0.8},
    "dismiss":  {"kind": "state", "key": "hidden", "weight": -1.0, "control": "hide"},
    "imported": {"kind": "outcome", "weight": 1.0}
  },
  "context_matches": {
    "region": {"document_field": "regions", "boost": 0.15}
  },
  "objective": {
    "action": "bookmark",
    "window_seconds": 86400,
    "positive_weight_only": false
  }
}'
```

#### Action Kinds & Parameters (`actions`)

Action names are arbitrary non-empty strings chosen by your app (`$visible` is reserved by the system and cannot appear in `actions`). An empty mapping (`"actions": {}`) is valid for pure retrieval/search surfaces. All `weight` values lie in $[-1.0, +1.0]$.

| Action `kind` | Required & Optional Fields | Behavioral Contract |
| --- | --- | --- |
| `observation` | `weight`, `reducer` (`"presence"` \| `"maximum"`), `saturates_at` (required iff `reducer == "maximum"`, $> 0$) | Aggregated within a rolling 24-hour window (`86,400s`) per `(app, actor, surface, document_id, action)`. `presence` applies `weight` once per window regardless of repeat pings. `maximum` requires a numeric event `value >= 0` and scales contribution to $\min(\text{value} / \text{saturates\_at}, 1) \times \text{weight}$, updating only when a higher peak arrives in the window. |
| `state` | `weight`, `key` (string), optional `control` (`"hide"`) | Reversible actor-document preference ordered by monotonic `state_revision` per `(app, actor, document_id, key)`. Event `value: true` activates the state; `value: false` clears it. Multiple actions (e.g., 1–5 star ratings) may share one `key` (`"rating"`). Adding `"control": "hide"` excludes the document from `/v1/recommend` while active, **without erasing its signed `weight`** from similarity scoring. |
| `outcome` | `weight` | Backend-confirmed conversion or milestone (e.g., completed purchase, retained subscription). Event ingestion requires a token with both `events` and `outcomes` scopes, plus `occurrence_id`, `occurrence_revision`, and `status` (`"confirmed"` or `"retracted"`). |

#### Context Boosts (`context_matches`) & Surface Objective (`objective`)

- **`context_matches`** *(optional)*: Keyed by top-level field names in the recommendation request's `context` object. Each rule specifies `{"document_field": "<metadata_key>", "boost": <0..1>}`. When the request `context[key]` is a string matching a string (or member of a string array) at `document.metadata[document_field]` (case-sensitive), `boost` is added once to the candidate's prior. **Constraint**: The sum of all boosts across `context_matches` must be $\le 1.0$ (or policy publication fails with `400 boost_budget`).
- **`objective`** *(optional)*: Names the target `action` (must exist in `actions`) and attribution `window_seconds` ($\ge 1$) used for visit scorer training, VW training, and randomized trials.
  - **`positive_weight_only`** *(boolean, default `false`, valid only when the objective action has `kind: "state"`)*: Tracks state acquisitions across every action sharing the same `key`, counting an end-of-window held state as positive **only** if it was written by an action whose policy `weight > 0`. Neutral (`0`) or negative (`< 0`) rating changes on the same `key` properly revoke a prior positive rating rather than disappearing from history.

### 2. Document Publication (`PUT /v1/documents/{document_id}`)

Publish a complete document at a monotonic `revision` using your host's `document_id`, visibility (`"restricted"` default, or `"public"`), optional free-form JSON `metadata`, and one or more named vector or graph `parts`. A `200 {"revision": N}` response guarantees all parts and visibility changes are durable and immediately searchable.

```sh
api -X PUT "$API/documents/$DOC" --data-binary '{
  "revision": 1,
  "visibility": "restricted",
  "metadata": {
    "cluster": "gardening-seedlings",
    "regions": ["us-east", "ca"]
  },
  "parts": [
    {"name": "title", "type": "dense", "space_id": "topics-v1", "vector": [1, 0, 0]},
    {"name": "terms", "type": "sparse", "space_id": "terms-v1", "indices": [5, 9001], "values": [0.4, 2.1]}
  ]
}'
```

> [!IMPORTANT]
> Tiny Rec stores normalized float32/sparse vectors, layout descriptors, visibility, metadata, and SHA-256 request fingerprints — **never raw source text**. Keep your canonical text, raw media, and encoder versions in your host database. When retrying a lost `PUT` at the same `revision`, resend the exact original payload (including part and coordinate order) so the pre-normalization fingerprint matches.

### 3. Catalog Relationships (`POST /v1/edges`)

Use the `catalog` scope to link items independently of document publication. For example, one actor can connect two movies in the same graph space.

```sh
api -X POST "$API/edges" --data-binary '{
  "space_id": "relations-v1",
  "edges": [
    {"source_id": "actor:lee", "relation": "appears_in",
     "targets": ["movie:0", "movie:encore"], "revision": 1}
  ]
}'
```

The first write returns `{"space_id":"relations-v1","applied":2,"unchanged":0}`. An identical retry returns `applied: 0` and `unchanged: 2`. Each batch contains 1–10,000 mutations in one space. Counts refer to individual targets after expansion.

- Give each mutation a `source_id`, positive integer `revision` and either a `target_id` or a nonempty array of unique `targets`. The optional `relation` defaults to `related` and has 1–64 characters. Self-loops and repeated source, relation and target combinations in one batch are invalid.
- `weight` defaults to 1 and must be positive and at most 100. `reverse_weight` defaults to the forward weight and accepts 0–100. Set it to `0` for one-way links such as creator endorsements.
- Revisions advance independently per source, relation and target in an app space. A stale or conflicting revision rejects the entire batch. To remove a link, send its key with a higher revision and `"deleted":true`, omitting both weights. The tombstone blocks stale retries until [cleanup](operations.md#edge-tombstone-retention). Automatic cleanup retains it for at least 30 days. Manual pruning can shorten the window. After cleanup an old retry can recreate the edge.
- A previously unpublished ID can bridge paths or act as a seed. Only published, eligible documents can appear as items. Withdrawing a document also disables its incident paths, even if withdrawal precedes the first edge. Republishing at a higher document revision restores live standalone links.

To manage links with a document instead, include a graph part in its `parts` array.

```json
{"name":"topics","space_id":"relations-v1","type":"graph",
 "edges":[{"relation":"tag","target_id":"tag:heist"}]}
```

A graph part allows up to 4,096 edge entries. Each needs a `relation` and one target form. The document supplies the source and revision. Replacing the document removes omitted inline links. Document writes leave standalone links and retained edge tombstones intact. A single graph part with `"edges":[]` is enough to publish an entity without numeric vectors.

Use `POST /v1/events` for viewer preferences such as likes and follows. Store only catalog relationships in the graph. Run [the local example](../examples/graph_recommendations.py) with `uv run --locked python examples/graph_recommendations.py` to try tag discovery, shared cast and directed endorsements.

---

## Vector spaces and queries

An application's first successful `PUT /v1/documents/{id}` automatically registers each `space_id` with its representation `type` and vector width. `POST /v1/edges` also registers a new graph space on first write. Space registrations persist across document withdrawals and server restarts. Attempting to publish or query an existing `space_id` with a different representation or vector dimension returns `400 incompatible_space` without modifying existing state.

Encode model lineage directly in `space_id` (for example, `ibm-granite/granite-embedding-97m-multilingual-r2@d0638e6c/cls-l2-512` or `splade-v3-en-2026`). Two models that both emit 384-dimensional vectors are **not** comparable unless trained into a shared aligned space (such as CLIP image/text towers).

| Part `type` | JSON Fields | Validation & Scoring Contract |
| --- | --- | --- |
| `dense` *(default)* | `name`, `space_id`, `vector` | Non-empty 1D array of finite numbers with non-zero Euclidean norm. Overflow-safe L2-normalized to `<f4` on ingest; scored via cosine similarity. |
| `sparse` | `name`, `space_id`, `type: "sparse"`, `indices`, `values` | Parallel non-empty arrays: unique integers in $[0, 2^{63}-1]$ and finite float32-range weights with at least one non-zero value after float32 conversion. Scored via unnormalized sparse inner product $x = \sum_{t} q_t d_t$, mapped for positive matches via $x / (1 + x)$. |
| `multivector` | `name`, `space_id`, `type: "multivector"`, `vectors` | Non-empty 2D array ($L \times D$) of finite non-zero rows sharing width $D$ ($L$ may vary freely across documents and queries). Each row is L2-normalized; scored via ColBERT late-interaction MaxSim $\frac{1}{|Q|} \sum_{i=1}^{|Q|} \max_{j=1}^{|D|} \langle q_i, d_j \rangle$. |
| `graph` | `name`, `space_id`, `type: "graph"`, `edges` | Directed or bidirectional edges traversed via degree-debiased Forward-Push (`ACL-RPPR`, $\le 6$ hops, `16,384`-edge cap per sign) with 75th-percentile self-calibration and `via_document_id` bridge provenance. Parallel relations sum additively per ordered pair. |

Multiple numeric parts published under the **same** `space_id` on one document (e.g., `title` and `summary` in `topics-v1`) compete by maximum part similarity per reference vector.

### Ephemeral Query Vectors (`seed_vectors`) & Seed IDs (`seed_document_ids`)

Any `POST /v1/recommend` call may supply request-scoped positive intent alongside (or instead of) stored actor history:

- **`seed_vectors`**: Array of `SeedVector` objects (as in document `parts`, with optional `name` and at least one edge for each graph seed) in **already-registered** app spaces. Ideal for search queries, uploaded photo queries ([`examples/query_vectors.py`](../examples/query_vectors.py)), or asymmetric query-tower embeddings.
- **`seed_document_ids`**: Array of catalog document IDs or known unpublished graph IDs acting as positive weight-`1.0` examples (e.g., onboarding topic cards or the currently viewed article on a `related-articles` surface). Public documents may act as seeds even when the feed's `eligibility` allowlist restricts display to articles only; restricted documents can only seed a request if included in the request's authorized `allowlist`.

For a temporary graph query, send `"seed_vectors":[{"type":"graph","space_id":"relations-v1","edges":[{"relation":"tag","target_id":"tag:heist"}]}]`. The first hop distributes the anchor’s mass across known targets in proportion to the supplied weights. As with named seeds, a restricted target requires an explicit allowlist entry. This creates no stored edges.

Neither `seed_vectors` nor `seed_document_ids` mutates the actor's persistent profile or grants access to unauthorized items.

### Combining Retrieval Methods

New surfaces created in Tiny Rec `1.0` (and `0.2`) default to **dense-first routing**:

| `feed` Policy Setting | Retrieval & Learning Behavior |
| --- | --- |
| `dense_first: true` *(default on new surfaces)* | Uses comparable dense spaces (equally weighted) whenever at least one authorized reference and one eligible document share a dense space; falls back to blending non-dense spaces only when no dense comparison exists in the request. |
| `dense_first: false` | Blends all comparable spaces equally on every request and disables autonomous VW learning. |
| `adaptive: true` *(default on new unweighted dense-first surfaces with nonzero `objective`)* | Logs post-selection `shadow_signals` on non-dense spaces and enables off-path VW challenger screening and 14-day 10% randomized trials. Can also opt pre-upgrade surfaces into dense-first adaptive learning. |
| `adaptive: false` | Keeps dense-first (or configured) retrieval fixed without background training or trials. |
| `space_weights: {"space-a": 2.0, ...}` | Explicitly selects active spaces and strictly positive relative weights. Overrides `dense_first` and disables autonomous VW trials. |
| `retrieval_mode: "cascade"` *(default)* \| `"exact"` | `cascade` can probe large dense indexes and shortlist before MaxSim. `exact` exhaustively scores every comparable eligible document. |

To rank by graph alone even when dense comparisons exist, set `"feed":{"space_weights":{"relations-v1":1}}`. Include your dense space in the weight map to blend both explicitly. With default dense-first routing, a graph signal measured only in the background has no effect on the current slate.

For one dense space blended with graph spaces, `cascade` adds graph discoveries to the dense IVF probe. Every reached eligible item carrying that dense space gets its actual cosine and the same calibrated like and dislike scoring as the other probed rows. Dense calibration uses a sample of up to 4,096 rows, so the penalty and fused prior can differ from `exact` on skewed embeddings. The graph walk has a [16,384-edge budget per sign](architecture.md#catalog-graphs-and-recommendation-paths) in both modes.

On large single-part dense spaces, `cascade` uses approximate search. The server builds the index at 150,000 documents per space by default. Authorization, hidden items and live updates apply before ranking. Approximation can change the candidate set and the calibrated priors. The recorded probabilities still describe the actual draw from the resulting pool. See [large dense catalogs](operations.md#large-dense-catalogs) for settings and benchmarking.

#### Within-Space & Cross-Space Scoring Mechanics

1. **Anisotropy-Calibrated Multi-Interest Pooling & Multi-Hop Graph Propagation**: Within each comparable numeric space, positive similarities are calibrated (removing the 30th-percentile shared cone baseline capped at `0.78` when $N \ge 8$ dense items are eligible) and aggregated across all positive references using 60% peak affinity plus 40% temperature-gated ($\tau = 0.06$) softmax neighborhood support. Within each `graph` space, positive and negative preferences propagate separately through up to 6 hops of degree-debiased Forward-Push (`ACL-RPPR`: $\alpha = 0.30$, $\varepsilon = 1.5 \times 10^{-4}$, in-degree discount $\beta = 0.35$, 75th-percentile self-calibration over reached candidates, and multi-hop-first `via_document_id` bridge attribution). Across all space types, collateral-safe negative repulsion subtracts explicit dislike affinity without wiping out orthogonal positive hobbies. (See [Research Foundation §3](research.md#3-multi-interest-geometry--anisotropy-calibrated-hybrid-retrieval) for exact equations.)
2. **Missing vs. Zero Signals**: Cross-space fusion computes the weighted mean strictly over spaces **comparable** for each candidate. A measured cosine of `0.0`—or an unreached eligible document that participates in a `graph` space—counts toward that candidate's fusion denominator; an absent space (e.g., an article without an `audio-v1` part or with zero presence in `relations-v1`) does not penalize or dilute the candidate's mean across its present spaces. Candidates matching no space remain eligible with `0.0` embedding prior.
3. **Two-Stage Hybrid Cascade (`cascade` vs. `exact`)**: When `retrieval_mode` is `"cascade"` and eligible catalog size exceeds `B = max(64, limit)`, `dense`, `sparse` and `graph` signals run first. The reranking union combines the top `B` fused preliminary candidates, the diversity/discovery-aware shortlist, the top `B` items from each individual cheap space, and any multivector-only items lacking cheap signals. Exact `multivector` MaxSim then scores only that union before final fusion and `B`-item pool truncation.

---

## Request a feed

Call `POST /v1/recommend` with a unique `request_id`, an `actor` (`{"kind": "user" | "guest", "id": "..."}`), target `surface`, `limit` (`1..1000`), and `eligibility` scope:

- `{"mode": "public"}`: All live (non-withdrawn) documents with `"visibility": "public"` in this app, minus active actor `hide` states.
- `{"mode":"public","tags":{"kind":"movie","region":["us","uk"]}}` selects public movies whose metadata matches either region. All keys must match. Each key accepts a nonempty string or nonempty array of unique nonempty strings. Matching checks exact, case-sensitive strings in top-level metadata fields or their arrays. Tags narrow display only, so other public documents can still seed the request.
- `{"mode": "allowlist", "document_ids": [...]}`: Only live documents explicitly listed by your backend (which may mix `public` and `restricted` items authorized for this actor), minus active `hide` states. An empty allowlist returns `"items": []`.

```sh
REQUEST=$(jq -n --arg id "$RUN_ID" --arg doc "$DOC" '{
  request_id: $id,
  actor: {kind: "user", id: "reader-7"},
  surface: "reading-guide",
  limit: 5,
  eligibility: {mode: "allowlist", document_ids: [$doc]},
  context: {region: "us-east"},
  history_complete: false
}')
FEED=$(api -X POST "$API/recommend" --data-binary "$REQUEST")
printf '%s\n' "$FEED" | jq .
```

### `RecommendRequest` Field Reference

| Field | Type | Required | Description |
| --- | --- | :---: | --- |
| `request_id` | `string` ($\ge 1$ char) | Yes | Client-generated idempotency key unique within `app`. Replays exact response for 24h from a lock-free WAL read snapshot (without acquiring a write lock) while items remain eligible at pinned revisions. |
| `actor` | `{"kind": "user"\|"guest", "id": string}` | Yes | Qualified identity (`user:<id>` and `guest:<id>` maintain separate profiles). Keep stable across surfaces within an app. |
| `surface` | `string` | Yes | Target surface name (must have a published policy). |
| `limit` | `integer` (`1..1000`) | Yes | Maximum number of ranked items to return. |
| `eligibility` | `object` | Yes | `{"mode": "public"}` with optional `tags`, or `{"mode": "allowlist", "document_ids": [...]}` (unique IDs). |
| `seed_document_ids` | `string[]` | No | Unique public, allowlisted or unpublished graph IDs used as positive examples. |
| `seed_vectors` | `SeedVector[]` | No | Request-scoped positive query vectors in registered spaces. |
| `context` | `object` | No | Arbitrary JSON object. String fields named in `context_matches` add boosts and feed VW shared features (`|s`). |
| `min_profile_revision` | `integer` ($\ge 0$) | No | Read-your-writes consistency watermark; returns `503 profile_watermark_unavailable` if stored profile revision is lower. |
| `history_complete` | `boolean` (default `false`) | No | Host attestation that the actor's prior app-wide `$visible` history is complete (used by offline discovery/serendipity evaluators). |
| `session_id` | `string` | No | Optional client session identifier. |

### `RecommendResponse` Schema

```json
{
  "decision_id": "9xK2mQpL0vR4nT8wY1zB3cD5",
  "policy_revision": 1,
  "profile_revision": 0,
  "items": [
    {
      "document_id": "seedlings-4f8c...",
      "document_revision": 1,
      "impression_token": "mN7pQ2rS9tV4wX8yZ1aB3cD6eF0gH5jK"
    }
  ]
}
```

An item can also contain `"via_document_id":"actor:lee"`. This names the strongest bridge or, for a direct connection, the seed. The field is omitted when there is no attributable positive graph contribution. The ID can be unpublished or outside the display filter. Check authorization separately before showing bridge details.

Retain `policy_revision` and each card's `impression_token` in your rendering layer so actual viewport exposures and card interactions can be linked back to this decision.

---

## Report exposure and feedback

A `/v1/recommend` response records an **assignment**, not an exposure. Send `$visible` when a card actually enters the user's viewport (e.g., $\ge 35\%$ visible), and attach the card's `impression_token` to downstream interactions originating from that card. Omit `impression_token` for organic actions taken outside recommendation cards (such as direct URL visits, search-by-ID, or edits from an account history page).

```sh
AT=$(uv run --locked --no-dev python -c 'from datetime import UTC, datetime; print(datetime.now(UTC).isoformat())')
BATCH=$(jq -n --arg at "$AT" --arg id "$RUN_ID" --argjson feed "$FEED" '
  $feed.items[0] as $item |
  {document_id: $item.document_id, impression_token: $item.impression_token,
   occurred_at: $at} as $common |
  {
    actor: {kind: "user", id: "reader-7"},
    surface: "reading-guide",
    policy_revision: $feed.policy_revision,
    events: [
      ($common + {event_id: ($id + "-seen"), action: "$visible"}),
      ($common + {event_id: ($id + "-open"), action: "opened", visit_id: ($id + "-visit")}),
      ($common + {event_id: ($id + "-save"), action: "bookmark", value: true, state_revision: 1})
    ]
  }')
api -X POST "$API/events" --data-binary "$BATCH" | jq .
```

### `Event` Payload Variants by Action Kind

All events require `event_id` (immutable app-unique ID), `action`, `document_id`, and RFC 3339 `occurred_at` (include timezone and fractional seconds; timestamps $> 1\text{s}$ ahead of server clock are rejected as `future_event`, and token-linked events predating their decision are rejected as `invalid_attribution`).

1. **Viewport Exposure (`action: "$visible"`)**: Requires `impression_token`. Does not alter `profile_revision` on its own, but anchors exposure fatigue, novelty, and outcome attribution windows.
2. **Observation (`kind: "observation"`)**: Optional `impression_token` and `visit_id` (connects multiple observations from one page view for the 10-second visit scorer). Requires nonnegative numeric `value` when `reducer == "maximum"`.
3. **Reversible State (`kind: "state"`)**: Requires Boolean `value` (`true` to set, `false` to clear) and integer `state_revision` ($\ge 1$). Optional `impression_token`.
4. **Confirmed Outcome (`kind: "outcome"`)**: Requires bearer token with `outcomes` scope, `occurrence_id`, integer `occurrence_revision` ($\ge 1$), and `status` (`"confirmed"` or `"retracted"`). Optional `impression_token`.

### Row-Level `EventBatchResponse` Handling

HTTP `200` returns the actor's committed `profile_revision` alongside one status object per submitted event in input order. **Always inspect per-row `status`**:

| Row `status` | Possible `code` Values | Meaning & Client Action |
| --- | --- | --- |
| `accepted` | *(omitted)* | Event committed. Pass returned `profile_revision` as `min_profile_revision` on the next `/v1/recommend` call for read-your-writes consistency. |
| `duplicate` | *(omitted)* | Identical `event_id` + payload already committed. Mark delivery complete. |
| `ignored` | `unknown_action`, `state_already_superseded`, `occurrence_already_superseded` | Recorded as non-effective (`effective = 0`). No retry needed unless action mapping was unintended. |
| `rejected` | `event_id_conflict`, `invalid_attribution`, `unknown_document`, `future_event`, `invalid_state`, `state_revision_conflict`, `untrusted_outcome`, `invalid_outcome`, `occurrence_binding_conflict`, `occurrence_revision_conflict`, `invalid_observation` | Row failed domain or authorization checks and was **not** written; valid siblings in the same batch were still committed. Fix producer bug before retrying with a corrected payload/ID. |

---

## Withdraw a document

Withdraw a document by passing a monotonically higher `revision` to `DELETE /v1/documents/{document_id}?revision=N`:

```sh
api -X DELETE "$API/documents/$DOC?revision=2"
```

Withdrawal commits a durable tombstone (`{"revision": 2}`), increments the app's catalog generation, and immediately excludes the document from `/v1/recommend` (and invalidates 24-hour idempotent replays containing that document). Repeating the same tombstone revision is idempotent, and pre-arrival tombstones prevent delayed older writes (`revision <= 2`) from resurrecting withdrawn content. Historical token-linked events on already-served impressions remain deliverable after withdrawal.

---

## Delete an actor profile

Use a dedicated backend token with the `profiles` scope. This operation can erase confirmed outcomes and active trial enrollments, even if the token has no event or outcome permissions.

```sh
curl --silent --show-error --fail-with-body -X DELETE "$API/profiles" \
  -H 'Authorization: Bearer local-erasure-token' \
  --url-query 'kind=user' --url-query 'id=reader-7'
```

Supply `kind` (`user` or `guest`) and a nonempty `id` exactly once each. Pass the raw ID to `--url-query` so it encodes characters such as `/`, `&` and spaces. Missing, duplicate or invalid values return `400 invalid_request`.

The example removes `user:reader-7` across every surface in `demo` in one transaction. It leaves `guest:reader-7` and other apps untouched. HTTP `200` returns `{"deleted": true}` if any rows were removed or `{"deleted": false}` for an unknown actor or an idempotent retry.

- **For a reset**, discard cached feeds and clear `min_profile_revision`. The next feed starts at revision `0` with no hidden items or history. A higher watermark returns `503 profile_watermark_unavailable` until new activity reaches it. Reusing an erased `request_id` creates a fresh decision.
- **For account deletion**, stop forwarding requests and queued events for the actor before erasing it. Old impression tokens cause row-level `rejected` results with `invalid_attribution`. Tiny Rec retains no actor tombstone, so valid tokenless organic activity can recreate the profile.

See [user data erasure](operations.md#user-data-erasure-gdpr--right-to-erasure) for operator previews, model retention and disk cleanup.

---

## Handle request errors and retries

All non-2xx HTTP responses return `{"code": "<machine_code>", "message": "<explanation>"}`:

| HTTP Status | `code` | Cause & Recommended Recovery |
| :---: | --- | --- |
| `400` | `invalid_json` | Malformed UTF-8/JSON or non-finite numbers (`NaN`, `Infinity`). Fix serializer. |
| `400` | `payload_too_large` | Body exceeds `max_body_bytes` (default `16 MiB`). Split event batches or prune oversized metadata. |
| `400` | `invalid_request` / `invalid_revision` | OpenAPI schema violation (e.g., `limit > 1000`, missing required fields, bad revision query param). |
| `400` | `vectors_required` | Legacy `"text"` part sent on a new document revision. Encode vectors in the host first. |
| `400` | `invalid_edge` | Invalid targets, duplicate triples, self-loops or invalid edge weights. |
| `400` | `invalid_vector` | Zero-norm vector, duplicate/negative sparse indices, or empty sparse weights. |
| `400` | `incompatible_space` | Reusing a registered `space_id` with a different `type` or vector dimension, or querying an unregistered space, or using reserved `__tiny_rec_legacy_384__`. |
| `400` | `unknown_objective` / `invalid_objective` / `boost_budget` / `invalid_experiment` / `invalid_feed` | Policy invariant violation (unmapped objective, `positive_weight_only` on non-state action, $\sum \text{boost} > 1$, experiment without nonzero objective, or `strict: true` with `diverse: false`). |
| `401` | `unauthenticated` | Missing or unrecognized `Authorization: Bearer <token>` header. |
| `403` | `forbidden` | Valid token lacks the endpoint's required scope (`catalog`, `policy`, `recommend`, `events`, `profiles`). |
| `404` | `unknown_surface` | Surface has no published policy in this `app` namespace. Publish a policy first. |
| `409` | `revision_conflict` | Document, edge or policy `revision` is older than current state, or equals current revision with different content. |
| `409` | `unknown_policy_revision` | Event batch references a `policy_revision` that does not exist on a known surface. |
| `409` | `idempotency_conflict` | Reused `request_id` on `/v1/recommend` with altered request parameters. Mint a fresh `request_id`. |
| `409` | `decision_superseded` | Matching `request_id` retry arrived after 24h expiry, or a previously returned item was withdrawn, hidden, de-authorized, or updated to a newer `document_revision`. Re-issue with a fresh `request_id`. |
| `503` | `profile_watermark_unavailable` | Stored actor `profile_revision` is below requested `min_profile_revision`. Retry after the event commits or clear the cached watermark after deletion. |
| `503` | `unavailable` | SQLite write lock contention exceeded `busy_timeout`. Safe to retry with the **exact same IDs** and payload. |

---

## Diversity and discovery

An optional `feed` object in `PUT /v1/surfaces/{surface}/policy` configures candidate clustering, repetition avoidance, unseen preference, exploration quotas, and retrieval routing:

```json
{
  "revision": 2,
  "actions": {
    "open": {"kind": "observation", "reducer": "presence", "weight": 0.1},
    "save": {"kind": "state", "key": "saved", "weight": 1.0}
  },
  "objective": {"action": "save", "window_seconds": 86400},
  "feed": {
    "dense_first": true,
    "adaptive": true,
    "retrieval_mode": "cascade",
    "diverse": true,
    "strict": false,
    "prefer_unseen": true,
    "cluster_field": "cluster",
    "similarity": 0.9,
    "interest_similarity": 0.8,
    "exploration": 0.2,
    "recent_seconds": 604800,
    "fresh_seconds": 604800
  }
}
```

### Complete `feed` Settings Reference

| Parameter | Default | Range / Enum | Effect on Shortlisting & Slot Selection |
| --- | :---: | --- | --- |
| `dense_first` | `true` *(new)* | `boolean` | Route via comparable dense spaces initially; falls back when no dense match exists. |
| `adaptive` | `true` *(new)* | `boolean` | Enable shadow signal measurement and background VW trial lifecycle when a nonzero `objective` is set. |
| `space_weights` | *(omitted)* | `{space_id: >0}` | Fixed relative weights overriding `dense_first` and disabling `adaptive` automation. |
| `retrieval_mode` | `"cascade"` | `"cascade"` \| `"exact"` | Use dense probes and shortlist before MaxSim (`cascade`) or score every eligible match (`exact`). |
| `diverse` | `true` | `boolean` | Round-robin across distinct clusters first, avoid adjacent cluster repeats, and separate cross-cluster pairs $\ge \text{similarity}$. |
| `strict` | `false` | `boolean` | Hard cap of 1 item per cluster (may return fewer than `limit` items). Requires `diverse: true`. |
| `prefer_unseen` | `true` | `boolean` | Prefer items neither seen (`$visible`), interacted with, nor passed as `seed_document_ids`, and subtract `0.35` from the prior of items shown within `recent_seconds`. |
| `cluster_field` | `"cluster"` | non-empty `string` | Top-level `metadata` key for explicit host grouping (`tag:<value>`). Items without a string tag join the nearest inferred leader (`doc:<id>`) at cosine $\ge \text{similarity}$ in ID order. |
| `similarity` | `0.9` | `[0.0, 1.0]` | Inclusive cosine threshold for inferred leader clustering and cross-cluster near-duplicate suppression. |
| `interest_similarity` | `0.8` | `[0.0, 1.0]` | Inclusive cosine threshold (or matching cluster) classifying a candidate as matching a known positive interest vs. `unexpected` discovery. |
| `exploration` | `0.2` | `[0.0, 1.0]` | Target share of slate slots (`floor(size * exploration + 0.5)` when positive interests exist) reserved for unseen, `unexpected` discovery candidates scored with an MMR diversity penalty (`-0.20 * max(0, prefix_sim)`). `0` disables interest/discovery slot partitioning. |
| `recent_seconds` | `604800` *(7d)* | integer $\ge 1$ | Lookback window for the `-0.35` recent-exposure prior deduction and `recent_similarity` novelty tracking. |
| `fresh_seconds` | `604800` *(7d)* | integer $\ge 1$ | Window from first `published` timestamp within which items are annotated `fresh: true` for diagnostics. |

### Slot Sampling & Host-Defined Controlled Experiments (`experiment`)

- **Plausible-Rival Sampling & Propensities**: Without an active VW CCB policy, each slot constructs its feasible candidate mask, filters out disliked (`prior < 0`) candidates when non-negative options exist, narrows exploration to plausible rivals within `0.25` utility of the slot leader (preserving at least `3` choices when available), selects the highest-scoring candidate **85%** of the time, and samples uniformly from the plausible mask **15%** of the time ($\epsilon = 0.15$). An activated VW CCB model replaces that draw with `--ccb_explore_adf`. Both paths record the exact conditional probability and hex `support` bitmask in `decisions.audit`.
- **Host-Configured A/B Controls (`experiment`)**: Adding an `experiment` block (`id`, `control_fraction` in $(0, 1)$, `window_seconds`, and `control` in `{"greedy", "unconstrained", "random", "recent", "popular", "context", "no_feed"}`) deterministically hashes actors into treatment vs. control on their first decision (disabling automatic VW trials on that revision). Every control arm still enforces `eligibility`, withdrawals, active `hide` states, and `request_id` idempotency. Note that `"no_feed"` intentionally returns `"items": []` to measure incremental lift over showing no recommender at all; see [Measure incremental outcomes](evaluation.md#measure-incremental-outcomes).
