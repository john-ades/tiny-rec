<div align="center">
  <img src="docs/assets/logo.png" alt="Tiny Rec Logo" width="136" />

  <h1>Tiny Rec</h1>

  <p><strong>Multi-interest recommendations, hybrid vector and multi-hop graph retrieval, and closed-loop contextual bandits on SQLite and Vowpal Wabbit—from User #1 on a single node to horizontally sharded multi-tenant fleets.</strong></p>

  <p>
    <a href="https://github.com/john-ades/tiny-rec/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/john-ades/tiny-rec/ci.yml?branch=main&label=CI" alt="CI Status" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-1.0.0-b43c1c" alt="Version 1.0.0" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11--3.14-116150" alt="Python 3.11–3.14" /></a>
    <a href="https://github.com/john-ades/tiny-rec/pkgs/container/tiny-rec"><img src="https://img.shields.io/badge/ghcr.io-amd64%20%C2%B7%20arm64-2496ed" alt="GHCR Multi-Arch Container" /></a>
    <a href="Dockerfile"><img src="https://img.shields.io/badge/wheel-141%20KB%20%C2%B7%20CPU--only-222720" alt="141 KB Wheel · CPU-Only" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-0BSD-blue" alt="0BSD License" /></a>
  </p>

  <p>
    <a href="#quickstart">Quickstart</a> ·
    <a href="#why-tiny-rec">Why Tiny Rec</a> ·
    <a href="#ecosystem-comparison">Comparison</a> ·
    <a href="#use-it-in-your-app">HTTP API</a> ·
    <a href="#interactive-simulations">Simulations</a> ·
    <a href="#research--benchmarks">Research &amp; Benchmarks</a> ·
    <a href="docs/README.md">Documentation</a>
  </p>
</div>

---

**Bring your own vectors and entity relationships, and tell Tiny Rec what your users value.** It returns a diversified, personalized slate of document IDs in milliseconds and adapts on the very next request—starting with User #1, with zero GPUs, zero external clusters, and one transactional SQLite file.

Your application backend owns source content, access control, and embedding encoders. Tiny Rec handles what stateless vector databases leave out and what heavyweight RecSys stacks overcomplicate: **anisotropy-calibrated multi-interest user profiles**, **reversible feedback (`save`, `dislike`, `undo`, `hide`) and zero-trace profile erasure**, **dense + sparse + ColBERT MaxSim + $N$-hop graph cascade retrieval**, **topic-clustered MMR discovery**, **bridge provenance (`via_document_id`)**, **exact counterfactual slate propensities**, and **autonomous Vowpal Wabbit challenger trials** gated on causal Intention-to-Treat lift.

---

## Why Tiny Rec

- **Useful From User #1, Reversible Forever**: New surfaces require zero pretraining. Cold feeds use anisotropy-calibrated dense priors that preserve multiple orthogonal hobbies without centroid collapse, repel explicit dislikes without collateral damage, cleanly reverse state undos and rating edits across revisions, and support atomic zero-trace actor erasure (`DELETE /v1/profiles`).
- **Hybrid Vector & Multi-Hop Graph Spaces (`Dense` + `Sparse` + `ColBERT MaxSim` + `Graph`)**: Publish any mix of dense vectors, sparse term weights (TF-IDF, BM25, SPLADE), variable-length token/patch matrices, and directed or bidirectional entity edges (`POST /v1/edges` or inline `graph` parts, including unpublished latent bridge hubs) under versioned `space_id`s. Columnar `float16` + `<f4` inverse-norm storage, CSR/CSC sparse postings, `~84 B/doc` CSR graph overlays, degree-debiased 6-hop Forward-Push (`ACL-RPPR`) with `via_document_id` bridge explanations, and `SphericalIVF ∪ Graph` two-stage `cascade` shortlisting cut memory by `69%–82%` while preserving exact `float32` ranking quality.
- **Bounded Two-Timescale User Memory**: Recent active interactions stay at full multi-part resolution while older history compresses into $O(1)$-probed, recency-decayed catalog medoids ($\le 16$ positive references)—keeping returning-reader latency flat regardless of lifetime history length.
- **Whole-Slate Diversity, Discovery & Exact Propensities**: Sequential Plackett-Luce / plausible-rival $\epsilon$-masked slot selection enforces cluster round-robins, per-interest shortlist quotas, and Maximal Marginal Relevance (MMR) discovery slots while logging exact conditional selection probabilities and hex `support` bitmasks for Off-Policy Evaluation (IPS, SNIPS, Doubly Robust).
- **Closed-Loop Learning With Causal Guardrails**: When configured with a nonzero objective and attested telemetry coverage, Tiny Rec privately logs post-draw `shadow_signals`, screens multi-pass residual Vowpal Wabbit models (with **Linear-PAL position debiasing**) via paired actor-cluster bootstrap ablations, and runs a **14-day 10% user-randomized canary trial** requiring Sample Ratio Mismatch ($p \ge 0.001$), Welch 95% CI lift, and `38 ms` p95 latency / fill / negative-feedback guardrails before full adoption.
- **Single-Node Simplicity, Multi-Core & Horizontal Fleet Scale**: Runs on Python 3.11–3.14 (macOS, Linux `x86_64`/`aarch64`, Windows `x64`, or [`Dockerfile`](Dockerfile)) with lock-free WAL snapshot scoring across CPU threads, `< 0.5 ms` incremental Base + Delta document and edge updates (`100k` 384-d docs in `89.4 MiB` heap / `7.8 ms` p50; `100k` 1.2M-edge graph in `+8.0 MiB` heap / `0.65 ms` walk; `1M` docs in `891 MiB` heap / `20.2–22.5 ms` p50), and **shared-nothing horizontal scaling** across isolated `app`/tenant SQLite shards behind standard L7 HTTP routing.

---

## Ecosystem Comparison

Tiny Rec occupies the architectural gap between **stateless vector databases**, **offline RecSys modeling libraries**, and **distributed multi-service recommender platforms**:

| Capability | **Tiny Rec (`1.0`)** | **Qdrant / Milvus / pgvector** | **Gorse** | **NVIDIA Merlin / RecBole** | **Implicit / LightFM** | **Raw Vowpal Wabbit** |
| --- | --- | --- | --- | --- | --- | --- |
| **Primary Role** | Stateful personalization, retrieval & bandit service | Stateless ANN vector database | Distributed CF recommender cluster | Deep / GPU RecSys training & benchmark suites | Batch matrix-factorization Python libraries | Core online ML & contextual bandit library |
| **Runtime Topology** | **1 process + 1 SQLite WAL / shard (multi-core CPU; shared-nothing L7 fleet)** | Server / cluster (Rust / Go / C++ / PG) | Master + Worker + Server + Redis + SQL | Python + PyTorch / TensorFlow + GPU | In-process Python batch fit | C++ / Python CLI & library |
| **First-User Cold Start (0 History)** | **Native** (seeds, query vectors, calibrated priors) | Query vector search only | Fallback to popular / latest / item tags | Requires historical training corpus | Cold without side features / refit | Requires pre-trained weights or exploration |
| **Dense + Sparse + ColBERT MaxSim** | **All three + 2-stage cascade** | Yes (Qdrant / Milvus); Dense only (`pgvector`) | Single dense / tag metadata | Custom neural towers | Sparse interaction matrices | Flat / quadratic feature namespaces |
| **Multi-Hop Entity Graphs & Provenance** | **`ACL-RPPR` ($\le 6$ hops) + latent hubs + `via_document_id`** | Metadata filters only (no multi-hop walk) | Item tags / 1-hop neighbors | Offline GNN trainers (`LightGCN` / `PinSage`) | Bipartite / side-feature MF | Flat feature namespaces only |
| **Signed Multi-Interest, `Undo` & Erasure** | **Built-in** (cone-calibrated, monotonic state keys & atomic 9-table erasure) | App must build external state | Positive/read feedback; batch rebuilds | Offline dataset retraining | Positive/implicit matrices; batch refit | App must manage state & feature replay |
| **Cluster Diversity & MMR Discovery** | **Sequential slot masks + per-hobby quotas** | Basic grouping / MMR query API | Category round-robin / replacement | Post-processing custom code | None (top-$K$ dot product) | None (requires custom ADF mask logic) |
| **Exact Ordered-Slate OPE Propensities** | **Logged per slot** + IPS / SNIPS / DR | No | No | Offline metrics only | Offline metrics only | Logs single/CCB draw; no storage ledger |
| **Online Bandits & Position Debiasing** | **VW `ccb` + `signals` + Linear-PAL** | No | Offline CF / factorization machines | Deep LTR / offline models | No | **Core engine** (used inside Tiny Rec) |
| **Built-in ITT A/B Trial & SRM Engine** | **14-day canary + Welch CI + p95 guards** | No | Basic online metrics dashboard | External experimentation platform | No | External experimentation platform |
| **Target Catalog Sweet Spot** | **$10^2\text{--}10^6$ active items / shard** *(linear across tenant shards)* | $10^4\text{--}10^9+$ vectors | $10^4\text{--}10^7$ items | $10^5\text{--}10^9$ interactions | $10^3\text{--}10^7$ items | Arbitrary stream volume |

> **When should you choose Tiny Rec?**
>
> Choose **Tiny Rec** when you have up to ~$10^6$ live items per tenant or shard (or many tenants sharded horizontally across stateless L7-routed nodes), already compute embeddings or lexical/tag features in your backend, enforce per-request visibility/allowlists, and want instant multi-interest personalization, reversible user controls, and statistically rigorous bandit learning without running Redis, Kafka, or GPU servers. For single global catalogs of $10^7\text{--}10^9$ vectors, use **Qdrant/Milvus** (either standalone or upstream to pass an `allowlist` shortlist into Tiny Rec), or **Gorse / Merlin** when training end-to-end collaborative embeddings across millions of users.

---

## Quickstart

### 1. Run a Complete Recommendation & Feedback Loop

From a checkout with [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.11–3.14, run [`examples/first_feed.py`](examples/first_feed.py) against an in-process temporary SQLite database:

```sh
env -u TINY_REC_TOKEN uv run --locked python examples/first_feed.py
```

A reader picks gardening at onboarding (`seed_document_ids`), receives a diversified two-item slate containing one familiar gardening pick and one discovery pick, saves the discovery article, and immediately receives a matching follow-up on the next unseeded request:

```text
Signed up for gardening
   Making compost for vegetable beds
   Photographing the night sky
Saved   Photographing the night sky
Next    Choosing a lens for portrait photography
```

### 2. Start the HTTP Server (`pip`, `uv`, or `Docker`)

```sh
# Install from PyPI (or run directly without installing via `uvx tiny-rec serve ...`)
pip install tiny-rec
export TINY_REC_CREDENTIALS='{"local-demo-token":{"app":"demo","scopes":["catalog","policy","recommend","events"]}}'
tiny-rec serve --host 127.0.0.1 --port 8000 --db .tiny-rec/service.sqlite
```

From a repository checkout with `uv`:

```sh
uv sync --locked --no-dev
uv run --locked --no-dev tiny-rec serve --host 127.0.0.1 --port 8000 --db .tiny-rec/service.sqlite
```

Or run the prebuilt multi-arch container (`linux/amd64` and `linux/arm64`) from GitHub Container Registry without cloning the repository or installing Python locally:

```sh
docker run --rm -p 127.0.0.1:8000:8000 -v tiny-rec-data:/data \
  -e TINY_REC_CREDENTIALS='{"local-demo-token":{"app":"demo","scopes":["catalog","policy","recommend","events"]}}' \
  ghcr.io/john-ades/tiny-rec:latest

# Or from a repository checkout via Docker Compose (or `docker build -t tiny-rec .`):
docker compose up -d
```

Interactive OpenAPI 3.1 explorer: `http://127.0.0.1:8000/docs` · Liveness probe: `http://127.0.0.1:8000/healthz` · Raw contract: [`src/tiny_rec/openapi.yaml`](src/tiny_rec/openapi.yaml).

---

## Use It in Your App

The [API reference](docs/api.md) covers all seven transactional HTTP operations.

| Endpoint | Scope | Role |
| --- | --- | --- |
| `PUT /v1/surfaces/{surface}/policy` | `policy` | Define action weights (`observation`, `state`, `outcome`), diversity/exploration rules, and surface objective |
| `PUT /v1/documents/{document_id}` | `catalog` | Publish or update a document's visibility, metadata, and named vector or graph parts at a monotonic `revision` |
| `DELETE /v1/documents/{document_id}?revision=N` | `catalog` | Commit a monotonic withdrawal tombstone |
| [`POST /v1/edges`](docs/api.md#3-catalog-relationships-post-v1edges) | `catalog` | Add, update or withdraw relationships independently of document revisions |
| `POST /v1/recommend` | `recommend` | Rank public items with optional metadata filters or items on an allowlist using profile history, `seed_document_ids`, or `seed_vectors` |
| `POST /v1/events` | `events` (+ `outcomes`) | Ingest `$visible` exposures, implicit observations, reversible state updates (`undo`/`hide`), and confirmed outcomes |
| [`DELETE /v1/profiles?kind={user\|guest}&id={id}`](docs/api.md#delete-an-actor-profile) | `profiles` | Erase one actor's history, preferences, outcomes and trial enrollments across all surfaces in the authenticated app |

### Vector and Graph Spaces

Documents can combine multiple named parts across versioned `space_id`s. A graph alone can connect movies through shared actors, discover related tags and explain a recommendation with `via_document_id`.

| Representation | Scoring Operator | Runnable Example |
| --- | --- | --- |
| **Dense** (`vector`) | L2-normalized cosine + 30th-percentile anisotropic cone calibration | [`examples/query_vectors.py`](examples/query_vectors.py) |
| **Sparse** (`indices`, `values`) | Inverted-index dot product with $x / (1 + x)$ positive saturation | [`examples/sparse_search.py`](examples/sparse_search.py) |
| **Multivector** (`vectors`) | Late-interaction ColBERT MaxSim ($\frac{1}{\|Q\|}\sum_i \max_j \langle q_i, d_j \rangle$) | [`examples/multivector_search.py`](examples/multivector_search.py) |
| **Graph** (`edges`) | Degree-debiased Forward-Push (`ACL-RPPR`, $\le 6$ hops, `16,384`-edge cap) + `via_document_id` | [`examples/graph_recommendations.py`](examples/graph_recommendations.py) |
| **Multimodal / Hybrid** | Missing-safe weighted fusion or two-stage `cascade` shortlisting | [`examples/multimodal_feed.py`](examples/multimodal_feed.py) · [`examples/hybrid_search.py`](examples/hybrid_search.py) |

```sh
uv run --locked python examples/graph_recommendations.py
uv run --locked python -m examples.hybrid_search
uv run --locked --group granite python -m examples.granite_embeddings
uv run --locked --group granite python -m examples.dense_first
```

*(Note: The core `tiny-rec` package contains no encoder dependencies. The optional `granite` extra (`pip install "tiny-rec[granite]"` or `uv run --group granite`) runs a pinned 97M multilingual ONNX model in the host example.)*

### Autonomous Dense-First Learning

Publishing a new surface policy with a nonzero `objective` starts **dense-first** immediately and enables autonomous learning ([operations playbook](docs/operations.md#automatic-dense-first-learning)):

```json
{
  "revision": 1,
  "actions": {
    "open": {"kind": "observation", "reducer": "presence", "weight": 0.1},
    "save": {"kind": "state", "key": "saved", "weight": 1.0}
  },
  "objective": {"action": "save", "window_seconds": 86400}
}
```

1. **Shadow Measurement**: Non-dense spaces are scored privately *after* each dense draw (`shadow_signals`) with zero serving bias.
2. **Out-of-Time Bootstrap Screening**: Once closed observation windows are attested (`tiny-rec coverage`), the off-path worker screens shared and reader-specific Vowpal Wabbit predictors via leave-one-space-out 95% actor-cluster bootstrap ablations against the active incumbent, calibrated dense prior, base rate, and shuffled labels.
3. **14-Day 10% Randomized Trial**: Passing challengers enroll 10% of eligible readers for 14 days. Promotion requires complete all-channel coverage (`--all-channels-revision`), $\ge 30$ readers/arm, Sample Ratio Mismatch $p \ge 0.001$, a favorable 95% Welch interval, internal p95 latency $\le \max(38\text{ ms}, 1.25 \times \text{p95}_0 + 1\text{ ms})$, and $\le 1\text{ pp}$ degradation in slate fill or negative feedback. Use `feed.adaptive: false` or `tiny-rec freeze` at any time to pin fixed behavior.

---

## Interactive Simulations

Launch **ten self-contained local web applications** backed by real public catalogs and an embedded Tiny Rec engine with a single command ([simulations guide](simulations/README.md)):

```sh
uv run --locked python -m simulations
# Or run via Docker without a local Python environment:
docker compose --profile demo up
```

Open **`http://127.0.0.1:8765/`**, pick any app, create a fictitious local account, choose starting preferences, and watch **Personalization scores (`-100` to `+100`)** and **`Via` graph bridge badges** shift live as you search, read for 8 seconds, rate items, or undo ratings in **Activity**:

| Simulation App | Catalog Source | Onboarding Example | Try Searching | Feedback Scale |
| --- | --- | --- | --- | --- |
| **Recipes** (`/#/recipes`) | 50 DummyJSON Recipes | Italian | `chicken` | 1–5 stars |
| **Restaurants** (`/#/restaurants`) | 130 UCI Restaurants (1,161 ratings) | Mexican | `San Luis Potosí` | 0–2 overall |
| **Dev guides** (`/#/guides`) | 339 English `tldr-pages` CLI docs | Version control | `git` | Not useful / Helpful |
| **Music** (`/#/music`) | 3,503 Chinook tracks & invoices | Jazz | `Miles` | Skip / Like |
| **Classic cars** (`/#/cars`) | 398 UCI Auto MPG vehicles | Japan | `Toyota` | Pass / Shortlist |
| **Art gallery** (`/#/art`) | 250 Cleveland Museum CC0 works | Painting | `oil` | Less like this / Favorite |
| **Boutique** (`/#/boutique`) | 9 Google Online Boutique items | Kitchen | `mug` | Pass / Want this |
| **Careers** (`/#/careers`) | 100 USDOL O*NET 29.3 occupations | Computing | `software` | Not for me / Interested |
| **Web archive** (`/#/web`) | 294 UCI Microsoft Web sections | Office | `office` | Skip / Useful |
| **Gift shop** (`/#/retail`) | 250 UCI Online Retail SKUs | Decor | `heart` | Pass / Want this |

For local academic benchmarks, pass `--movielens` (9,742 films, 100,836 timestamped GroupLens ratings) or `--ebnerd /path/to/ebnerd_demo` (licensed Danish news behavior logs with `pyarrow`).

---

## Research & Benchmarks

Tiny Rec is engineered as a **reproducible, publication-grade baseline** for small-data, low-overhead personalization. Every algorithmic component—from 30th-percentile anisotropic cone removal, streaming $\tau=0.06$ multi-interest pooling, and degree-debiased `ACL-RPPR` multi-hop graph propagation to plausible-rival Plackett-Luce masks and Linear-PAL slot-position debiasing—was validated via staged ablations with single-touch held-out test splits and documented negative results.

👉 **[Read the full Research Foundation & Whitepaper Manuscript (`docs/research.md`)](docs/research.md)**

### Headline Empirical Results (`v1.0.0`)

| Benchmark / Workload | Key Measurement | Verified Result |
| --- | --- | --- |
| **Signed Multi-Interest Retrieval** (`evals/adaptive --split test`) | Greedy / Sampled `multi` (2 likes, 1 dislike) $\text{NDCG}@5$ | **`0.8964`** (`+0.3213` over uncentered baseline) / **`0.9359`** (`24/24` dense parity) |
| **Cold-Start Diversity vs. Relevance** (`evals/cases`, Granite 97M) | $\text{ClusterNDCG}@5$ / Near-duplicate slates ($\cos \ge 0.90$) | **`0.9908`** (`100%` cluster coverage) / **`0.0%`** near-dup slates (vs. `87.5%` greedy) |
| **3-Space Hybrid Cascade & Bandits** (`evals/hybrid`, 208 docs) | Two-stage `cascade` top-5 recall / CCB `fixture_vw` $\text{NDCG}@5$ | **`100.0%` (`40/40`)** exact recall (`0.9789` NDCG) / **`0.9015`** (`+0.0695` via plausible masks) |
| **Multi-Hop Graph & Bridge Provenance** (`evals/graph`, 319 docs + 131 hubs) | Held-out `hybrid_graph` / `vw_signals` $\text{NDCG}@5$ · `via_accuracy` · Anti-spam | **`1.000` greedy (`0.9329` / `0.9748` sampled)** · **`100%` `via`** · **`0.0%` spam/hub leak** (vs. `0.0256` dense / `0.0678` 1-hop) |
| **Position-Biased Ranking** (4-slot steep decay `[0.92..0.12]`) | Counterfactual Slot-0 Brier error with Linear-PAL `\|b` | **`0.0775`** (**`-43.0%`** error vs. 1-pass un-debiased `0.1358`) |
| **Chronological MovieLens** (`100,836` ratings, 80/20 global cut) | Out-of-time test Log Loss / Brier / PR-AUC (`signals` vs. `prior`) | **`0.5657`** vs. `0.5721` log loss · **`0.1920`** Brier · **`0.7437`** PR-AUC (`74/116` actors improved) |
| **10,000-Document Scale** (`evals/bench`, 384-d HTTP + SQLite WAL) | Warm `recommend` / `returning` / `events` latency | **`2.43–2.83 ms` p50 (`3.32 ms` p95, `345+ req/s`)** · `85.6 MB` RSS · `0.4 ms` 1-doc write refresh |
| **100,000-Document Exact Scale** (384-d `float16` + `<f4` `inv_norm`) | Exhaustive `recommend` (1-seed / 16-ref / 1-hide) & catalog heap | **`7.79 ms` / `18.19 ms` / `12.53 ms` p50** (`131 req/s`) · **`89.4 MiB` heap** (`175.8 MB` RSS, `0.2 ms` refresh) |
| **250k–1M Spherical `IVF-Flat` Scale** (384-d `cascade`, `<1.5%` index RAM) | `250k` (16-ref + 1-hide) / `1,000,000` (1-seed) p50 & catalog heap | **`22.02 ms` p50 (`223.0 MiB` heap)** at `250k` · **`20.16 ms` p50 (`891.1 MiB` heap)** at `1M` |
| **100k–1M Graph CSR & `IVF ∪ Graph`** (`6–12` edges/doc, `16,384`-edge cap) | `100k` `1.2M`-edge CSR & signed walk / `1M` (`384-d` + `6M` edges) `cascade` p50 | **`8.02 MiB` CSR · `0.65 ms` 16-ref walk · `0.41 ms` 10-edge delta** · **`22.54 ms` p50 at `1M`** (`11.1%` dense rows scored) |
| **3-Space Hybrid Memory & Rerank** (`dense+sparse+MaxSim`) | `25k` 3-space `cascade` p50 & heap / `1k` learned VW rerank p95 | **`15.22 ms` p50 (`63.5 MiB` heap, `-81.5%` RAM)** · `1k` learned rerank **`4.49 ms` p50 / `4.69 ms` p95** |
| **Storage, Delta Ledgers & Packaging** | Per-doc RAM & disk / 1-hide delta inventory / wheel size | **`~0.96 KB/doc` RAM · `2,138 B/doc` disk** · **`101 B` hide-delta** (vs. `504 KB`) · **`141 KB`** wheel |

### Reproduce Offline Gates & Benchmarks Locally

```sh
uv sync --locked --group dev --group eval

# Quality & retrieval regression gates (use fresh output paths)
uv run --locked --group eval python -m evals cases    --gates evals/gates.json          --output /tmp/cases.json    --plot /tmp/cases.png
uv run --locked --group eval python -m evals hybrid   --gates evals/hybrid-gates.json   --output /tmp/hybrid.json   --plot /tmp/hybrid.png
uv run --locked --group eval python -m evals adaptive --gates evals/adaptive-gates.json --output /tmp/adaptive.json --plot /tmp/adaptive.png
uv run --locked --group eval python -m evals graph    --gates evals/graph-gates.json    --output /tmp/graph.json    --plot /tmp/graph.png

# Throughput, latency percentiles, RSS & SQLite storage benchmarks (10k HTTP & 250k IVF fast-load)
uv run --locked --group eval python -m evals bench --documents 10000 --requests 50 --limit 10 --output /tmp/bench-10k.json --plot /tmp/bench-10k.png
uv run --locked --group eval python -m evals bench --fast-load --documents 250000 --requests 20 --workers 4 --ivf-min-docs 150000 --output /tmp/bench-250k.json
uv run --locked --group eval python -m evals bench --fast-load --documents 250000 --edges-per-doc 8 --requests 20 --workers 4 --output /tmp/bench-graph.json
```

---

## Documentation

- **[Documentation Overview (`docs/README.md`)](docs/README.md)** — Guided tour, core design invariants, horizontal scaling model, and lifecycle diagrams.
- **[System Architecture & Internals (`docs/architecture.md`)](docs/architecture.md)** — Module breakdown, SQLite schema (27 core tables and 2 scorer tables), columnar `float16 + inv_norm`, CSR/CSC & `GraphIndex` storage, signed-code Base + Delta overlays, `SphericalIVF ∪ Graph`, lock-free multi-core concurrency, and horizontal sharding topologies.
- **[HTTP & Python API Reference (`docs/api.md`)](docs/api.md)** — Bearer scopes, all seven `/v1/*` operations (`POST /v1/edges`, `eligibility.tags`, `via_document_id`), graph and vector spaces, action state machines, error codes, and diversity settings.
- **[Operations & CLI Playbook (`docs/operations.md`)](docs/operations.md)** — Bare-metal, Docker & horizontally sharded L7 fleet deployment, `--vector-dtype` & `--ivf-min-docs` tuning, all 13 `tiny-rec` CLI commands including `delete-profile`, coverage attestation, adaptive trials, 30-day self-cleaning edge tombstones, `prune --compact-audits`, backups, and `0.1 → 1.0` migration.
- **[Evaluation & Causal Testing Guide (`docs/evaluation.md`)](docs/evaluation.md)** — All 9 `python -m evals` commands (`cases`, `hybrid`, `graph`, `adaptive`, `report`, `signals`, `ratings`, `bench`, `train-cost`), exhaustive judgments, preference-shift trajectories, ordered-slate OPE (IPS/SNIPS/DR), Intention-to-Treat A/B experiments, and `--fast-load` / `--edges-per-doc` large-catalog benchmarking.
- **[Research Foundation & Whitepaper (`docs/research.md`)](docs/research.md)** — Mathematical derivations, degree-debiased `ACL-RPPR` multi-hop graph propagation, calibrated half-precision & sub-linear `SphericalIVF ∪ Graph` systems architecture, literature review (38 references), staged ablations, `10k–1M` scaling benchmarks, negative results, and multi-clock roadmap.
- **[Interactive Simulations (`simulations/README.md`)](simulations/README.md)** — Dataset attributions, `relations-v1` entity graphs with live `Via` bridge badges, and display-window training across 10+2 local apps.

---

## Development

Run the core checks locally with Python 3.11–3.14 and the locked development tools.

```sh
uv sync --locked --group dev --group eval
uv run --no-sync ruff check src evals examples simulations tests
uv run --no-sync ty check src evals examples simulations tests
uv run --no-sync pytest -q -ra --durations=10
uv build
```

By default, pytest enforces latency and throughput targets. Run on an idle machine
for repeatable measurements. On shared runners, append `--report-only-timings` to
the pytest command to report missed timing targets as warnings. All workloads
still run and correctness, memory, and concurrency assertions remain mandatory.

The [CI workflow](.github/workflows/ci.yml) runs on Ubuntu for every push and pull
request (and adds macOS on release tags, scheduled runs, and manual dispatches),
limits BLAS to one thread per operation, runs the offline examples and benchmark,
and tests a wheel built from the source distribution in a fresh environment.
Pushing a `v*` tag triggers the [release workflow](.github/workflows/release.yml),
which verifies version consistency across `pyproject.toml`, `tiny_rec.__version__`,
and `openapi.yaml`, runs the full Ubuntu + macOS CI matrix, and publishes the signed
`sdist` and `wheel` to PyPI via OIDC Trusted Publishing.

---

## License

Tiny Rec source code is released under the **[BSD Zero Clause License (`0BSD`)](LICENSE)** — public-domain-equivalent permissive licensing with no attribution requirement. Third-party datasets downloaded on demand by optional simulations and evaluations retain their upstream terms; see [`simulations/README.md`](simulations/README.md#source-data).
