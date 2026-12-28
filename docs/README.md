# Tiny Rec Documentation

Welcome to the complete technical documentation for **Tiny Rec (`1.0.0`)** — a low-memory multi-interest recommendation, hybrid vector retrieval, and contextual bandit engine backed by transactional SQLite and Vowpal Wabbit that scales from embedded single-node setups to multi-core, horizontally sharded multi-tenant fleets ($10^2\text{--}10^6+$ items per shard).

Tiny Rec sits behind your trusted application backend. Your application owns user authentication, access control, source content, and embedding generation; Tiny Rec maintains versioned multi-space vector indexes, adapts user profiles immediately from the first interaction, enforces slate-level diversity and discovery constraints, logs exact counterfactual propensities, and runs guardrailed randomized trials before adopting learned ranking policies.

---

## Documentation Map

| Guide | Audience | What It Covers |
| --- | --- | --- |
| **[System Architecture & Internals](architecture.md)** | Systems Engineers, Contributors | Module topology, lock-free WAL snapshot dataflow, transactional SQLite schema (25 core tables and 2 scorer tables), columnar `float16 + inv_norm` & CSR/CSC storage, Base + Delta incremental catalogs, spherical `IVF-Flat`, horizontal sharding topologies, and embedded Python `Engine` usage. |
| **[HTTP & Python API Reference](api.md)** | Backend & Application Engineers | Bearer token scopes & tenant isolation, complete wire schemas for all 6 `/v1/*` endpoints including [profile deletion](api.md#delete-an-actor-profile), vector space registration (`dense`, `sparse`, `multivector`), `cascade` vs. `exact` retrieval, action semantics (`observation`, `state`, `outcome`, `$visible`), idempotency, watermarks, and error codes. |
| **[Operations & CLI Playbook](operations.md)** | Operators, SREs, ML Engineers | Bare-metal, Docker & horizontally sharded L7 fleet deployment, `--vector-dtype` and `--ivf-min-docs` sizing, all 13 `tiny-rec` CLI subcommands including `delete-profile`, autonomous dense-first learning lifecycle, manual model governance, telemetry coverage attestation, streaming `prune`, online backups, and `0.1 → 1.0` migration. |
| **[Evaluation & Causal Testing Guide](evaluation.md)** | Data Scientists, ML Engineers | Offline quality regression checks (`cases`, `hybrid`, `adaptive`), live snapshot reports (`report`), out-of-time signal ablations (`signals`, `ratings`), off-policy slate estimators (IPS/SNIPS/DR), intention-to-treat A/B analysis, and large-scale benchmarking (`bench --fast-load`, `train-cost`). |
| **[Research Foundation & Whitepaper](research.md)** | Researchers, ML Architects | Formal mathematical derivations, radial-norm-calibrated `float16` quantization, incremental Base + Delta stores, spherical `IVF-Flat`, lock-free optimistic concurrency, anisotropy-calibrated multi-interest pooling, two-timescale medoids, Linear-PAL position debiasing, `10k–1M` ablations, and bibliography. |
| **[Interactive Simulations Guide](../simulations/README.md)** | Everyone | Running 10 zero-setup local web applications (plus optional MovieLens and EB-NeRD research catalogs) against an embedded Tiny Rec instance. |
| **[OpenAPI 3.1 Specification](../src/tiny_rec/openapi.yaml)** | Tooling & Code Generators | Machine-readable wire contract validated directly by the FastAPI server at runtime (`GET /openapi.json`). |

---

## Core Design Principles

1. **Bring Your Own Vectors, Zero GPU Runtime**: Tiny Rec decouples representation generation from stateful personalization. Your publisher encodes items using any dense encoder, sparse lexical/SPLADE model, or ColBERT-style token matrix and writes versioned parts under an app-scoped `space_id`. The serving engine runs in pure Python 3.11, NumPy/SciPy, SQLite, and Vowpal Wabbit (`~114 KB` wheel, no model downloads or GPU dependencies).
2. **Strict Trust & Authorization Boundary**: Bearer tokens isolate multi-tenant `app` namespaces and enforce least-privilege scopes (`catalog`, `policy`, `recommend`, `events`, `outcomes`, `profiles`). Every recommendation call filters candidates to the host-authorized `public` pool or explicit `allowlist` *before* vector scoring, clustering, or exploration. Seeds and temporary query vectors never grant document visibility.
3. **Useful From User #1, Reversible Forever**: New surfaces require zero pretraining. Cold and early feeds use anisotropy-calibrated multi-interest dense priors that adapt on the very next request after a save, rating, or dislike. State actions carry monotonic `state_revision` counters and shared keys so undos, rating changes, and backend outcome retractions cleanly reverse both live taste profiles and downstream training labels, while `DELETE /v1/profiles` atomically erases an actor across all tables without leaving tombstones.
4. **Whole-Slate Diversity, Discovery & Exact Propensities**: Feeds are constructed sequentially slot-by-slot across explicit or cosine-inferred topic clusters (`spaces-cosine-v2`), reserving room for secondary user hobbies and Maximal Marginal Relevance (MMR) discovery slots while recording exact conditional selection probabilities and feasible action bitmasks (`support`).
5. **Evidence-Gated Learning & Causal Humility**: Predictive improvement on logged displays never automatically implies causal user benefit. Tiny Rec separates post-selection `shadow_signals` logging, strict out-of-time actor-bootstrapped validation, and 14-day 10% user-randomized Intention-to-Treat (ITT) trials gated on all-channel coverage, Sample Ratio Mismatch (SRM), Welch confidence intervals, p95 latency, list fill, and negative feedback.
6. **Lock-Free Multi-Core Concurrency & Shared-Nothing Horizontal Scale**: Within each node, HTTP recommendations release their SQLite WAL read snapshot before running tiled BLAS / `SphericalIVF` retrieval and thread-local Vowpal Wabbit inference across CPU cores, committing decisions in `< 0.5 ms` optimistic write transactions while single-document writes refresh via `< 0.5 ms` Base + Delta segments (`~1 KB/doc` RAM). Across nodes, strict `app`-namespace isolation in all 27 SQLite tables lets fleets shard tenants, regions, or cohorts horizontally behind any stateless L7 HTTP router with zero distributed coordination.

---

## End-to-End Lifecycle Overview

```mermaid
flowchart LR
    subgraph Host["Trusted Application Backend"]
        Enc["Host Encoders\n(Dense / Sparse / Multivector)"]
        Auth["Access Control\n& Catalog Store"]
        UI["Client Surface\n(Web / Mobile / API)"]
    end

    subgraph TinyRec["Tiny Rec Service (Single SQLite WAL Store)"]
        Cat["Versioned Catalog\n& Space Registry"]
        Pol["Surface Policy\n& Action Semantics"]
        Rank["Multi-Interest Retrieval\n& Constrained Slate Selector"]
        Ledger["Decision Audit, Propensities\n& Reversible Event Ledger"]
        Learn["Off-Path VW Challenger\n& 14-Day Canary Trial"]
    end

    Enc -->|"PUT /v1/documents/{id}"| Cat
    Auth -->|"PUT /v1/surfaces/{s}/policy"| Pol
    UI -->|"View Feed"| Auth
    Auth -->|"POST /v1/recommend\n(actor, eligibility, seeds)"| Rank
    Cat --> Rank
    Pol --> Rank
    Rank -->|"Ordered IDs +\nimpression_tokens"| Auth
    Rank -->|"Audit + Shadow Signals"| Ledger
    UI -->|"$visible, opens, saves,\ndislikes, undos"| Auth
    Auth -->|"POST /v1/events"| Ledger
    Auth -->|"DELETE /v1/profiles"| Ledger
    Ledger -->|"Two-Timescale Profile\n(Next Request)"| Rank
    Ledger -->|"Attested Closed Windows"| Learn
    Learn -->|"Validated Challenger /\nPromoted VW Model"| Rank
```

---

## Where to Start

- **Run a 5-second local loop**: Execute `env -u TINY_REC_TOKEN uv run --locked python examples/first_feed.py` from a repository checkout, or explore the 10 interactive apps via `uv run --locked python -m simulations`.
- **Integrate your backend**: Follow **[HTTP & Python API Reference](api.md)** to configure credentials, publish a surface policy, index multi-part documents, request feeds, stream exposure/feedback events, and erase actor profiles.
- **Operate in production**: Read **[Operations & CLI Playbook](operations.md)** for Docker/systemd deployment, coverage attestation, adaptive model monitoring, scheduled `tiny-rec prune` maintenance, and `tiny-rec delete-profile` user data erasure.
- **Understand the math and experiments**: Dive into **[Research Foundation & Whitepaper](research.md)** for complete algorithmic derivations, ablation tables, and academic citations.
