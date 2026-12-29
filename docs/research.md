# Tiny Rec: Low-Overhead Multi-Interest Vector and Graph Retrieval, Constrained Slate Bandits, and Horizontally Sharded Transactional Signal Learning

> **Whitepaper & Research Reference (`tiny-rec 1.0.0`)**
>
> *This document provides the formal mathematical formulations, architectural rationale, evaluation metric definitions, staged ablation experiments, `10k–1M` scaling analyses, negative results, and literature citations underlying Tiny Rec. It is structured directly as an arXiv-grade technical manuscript (`cs.IR` / `cs.LG` / `cs.DB`) and serves as the scientific foundation for future research extensions.*

---

## Abstract

Modern open-source recommendation infrastructure bifurcates into two extremes: (i) stateless approximate nearest-neighbor (ANN) vector databases that lack stateful user event ledgers, multi-hop entity graph traversal, reversible feedback semantics, diversity-constrained slate sampling, and counterfactual propensity logging; and (ii) multi-node, GPU-dependent deep recommendation and graph neural network (GNN) pipelines that require large interaction volumes and batch retraining before delivering personalized utility. Many practical applications—ranging from specialized SaaS products and digital libraries to multi-tenant platforms ($10^2\text{--}10^6$ active items per tenant or shard, scaling linearly across shared-nothing horizontal fleets)—operate in a **small-to-medium-data, zero-GPU regime** where recommendations must be useful from the very first user, traverse multi-hop catalog relationships (shared cast, emergent tags, directed social endorsements) in sub-millisecond time, adapt immediately to saves, dislikes, and undos, respect strict per-request access controls, and prove causal incremental value before promoting learned models.

We present **Tiny Rec**, a zero-GPU, SQLite-backed multi-interest recommendation and experimentation engine (`~114 KB` Python wheel) built on a *bring-your-own-vectors-and-graphs* boundary supporting arbitrary dense, sparse, ColBERT-style late-interaction multivector, and directed/bidirectional relational graph spaces (including unpublished latent bridge vertices). We diagnose four algorithmic failure modes that degrade small-sample recommenders—*anisotropic negative collateral damage* in transformer embedding cones, *super-hub popularity collapse and exponential hairball blowup* in uniform multi-hop graph traversal, *tail-propensity contamination* under uniform $\epsilon$-greedy slate exploration, and *one-pass SGD miscalibration and position shortcutting* in small-sample online learners—alongside Python/SQLite single-writer memory and latency cliffs past $10^5$ items, introducing eight low-overhead remedies: (1) **30th-percentile eligible-cone baseline calibration** with **streaming temperature-gated ($\tau = 0.06$) multi-interest pooling** and **collateral-safe negative repulsion**; (2) **dual-channel degree-debiased 6-hop Forward-Push (`ACL-RPPR`)** with **`16,384`-edge physical work bounds, $\beta = 0.35$ in-degree popularity discounting, quartile self-calibration, and multi-hop-first `via_document_id` bridge provenance**; (3) **active-time-anchored two-timescale profile compression** combining recent exact interactions with $O(1)$-probed recency-decayed catalog medoids; (4) **leak-free 10-second `as-of` implicit visit scoring** with actor-volume-capped L2 logistic regression; (5) **plausible-rival Plackett-Luce / $\epsilon$-masked sequential slate construction** with per-interest shortlist quotas, Maximal Marginal Relevance (MMR) discovery slots, and exact ordered-slate propensities; (6) **multi-pass residual-anchored Vowpal Wabbit signal predictors** with cross-space concordance features, hierarchical reader shrinkage, and **Linear-PAL display-position debiasing**; (7) **autonomous dense-first shadow logging, actor-bootstrapped leave-one-space-out screening, and 14-day user-randomized Intention-to-Treat (ITT) canary trials**; and (8) **radial-norm-calibrated `float16` columnar stores, signed-code `Base + Delta` vector and CSR graph overlays, sparse `Signal.members` readout, `SphericalIVF ∪ Graph` exact-backfill cascade, lock-free optimistic WAL concurrency, and shared-nothing horizontal `app` sharding**.

Across held-out multi-space and multi-hop graph benchmarks, chronological MovieLens evaluations ($100,836$ timestamped ratings), position-confounded synthetic ledgers, and $10^4\text{--}10^6$-document scaling benchmarks, Tiny Rec lifts held-out signed multi-interest greedy $\text{NDCG}@5$ by **$+0.3213$** (`0.5751 → 0.8964`), achieves **`1.000` held-out multi-hop graph $\text{NDCG}@5$** (`0.9329` / `0.9748` sampled) and **`100%` `via_document_id` bridge accuracy** across five structural graph tasks (vs. `0.0256` dense-only and `0.0678` 1-hop, with `0.0%` inbound spam or 300-item super-hub leakage), improves conditional contextual bandit ($\text{CCB}$) hybrid reranking by **$+0.0695$** (`0.8320 → 0.9015`), reduces top-slot position-bias Brier error by **$43.0\%$** (`0.1358 → 0.0775`), reverses out-of-time MovieLens log-loss deficits against calibrated priors (`0.5806 → 0.5657` vs. `0.5721` prior), cuts `100k`-item dense and 3-space hybrid memory by **$69.0\%\text{--}81.5\%$** (`89.4 MiB` heap at `100k` dense; `+8.02 MiB` CSR heap and `0.65 ms` 16-ref signed walk for `1.2M` power-law edges), reduces single-document and 10-edge update stalls to **`0.2–0.4 ms`**, and serves `100k` exhaustive feeds at **`7.79 ms` p50** (`131 req/s`) and `1M`-document `SphericalIVF` / `SphericalIVF ∪ Graph` (`6M` edges) feeds at **`20.16–22.54 ms` single-worker p50** (`891 MiB` dense heap, scoring `11.1%` of dense rows).

---

## Table of Contents

1. [Introduction & System Design Thesis](#1-introduction--system-design-thesis)
2. [Problem Formulation & Reversible Event Calculus](#2-problem-formulation--reversible-event-calculus)
3. [Multi-Interest Geometry & Anisotropy-Calibrated Hybrid Retrieval](#3-multi-interest-geometry--anisotropy-calibrated-hybrid-retrieval)
4. [Two-Timescale Medoid Profile Compression & Implicit Visit Scoring](#4-two-timescale-medoid-profile-compression--implicit-visit-scoring)
5. [Constrained Slate Selection, Plausible-Rival Masks & Exact Propensities](#5-constrained-slate-selection-plausible-rival-masks--exact-propensities)
6. [Small-Sample Vowpal Wabbit Learning & Linear-PAL Position Debiasing](#6-small-sample-vowpal-wabbit-learning--linear-pal-position-debiasing)
7. [Autonomous Closed-Loop Validation & Guardrailed Randomized Trials](#7-autonomous-closed-loop-validation--guardrailed-randomized-trials)
8. [Evaluation Metric Taxonomy & Epistemic Hierarchy](#8-evaluation-metric-taxonomy--epistemic-hierarchy)
9. [Empirical Evaluation, Staged Ablations & Negative Results](#9-empirical-evaluation-staged-ablations--negative-results)
10. [Limitations, Threats to Validity & Future Research Directions](#10-limitations-threats-to-validity--future-research-directions)
11. [References](#11-references)

---

## 1. Introduction & System Design Thesis

Deploying personalized feeds in modern software applications typically forces an architectural compromise. If an engineering team adopts a vector database (e.g., Qdrant, Milvus, pgvector), it gains fast similarity search over precomputed embeddings, but must hand-roll multi-interest user profiling, explicit dislike repulsion, exposure fatigue tracking, topic deduplication, serendipity budgeting, counterfactual propensity logging, and A/B trial evaluation in application glue code. Conversely, adopting an industrial multi-stage recommender stack (e.g., distributed two-tower trainers, Redis feature stores, and online neural rerankers) introduces substantial operational overhead and suffers acute cold-start degradation until thousands of user interactions accumulate [[27]](#ref-27).

Tiny Rec explores a third architectural point: **a self-contained transactional personalization shard** that delegates raw representation extraction (text, image, audio, lexical, or token-matrix embeddings) to the host publisher while executing all stateful retrieval, constrained slate sampling, propensity logging, online bandit/logistic learning, and causal randomized trial governance inside one Write-Ahead Logged (`WAL`) SQLite store per tenant or shard—scaling vertically to $10^6+$ items per shard in `< 1 GiB` RAM, concurrently across CPU cores via lock-free WAL read snapshots, and horizontally across shared-nothing L7-routed fleets.

### Core Architectural Commitments

1. **Decoupled Encoders, Strictly Typed Vector & Relational Graph Spaces**: Encoders evolve rapidly while personalization state (exposures, reversible ratings, attribution windows, trial enrollments) must remain durable and auditable. By enforcing app-scoped, immutable `(space_id, kind, width)` contracts ([`vectors.py`](../src/tiny_rec/vectors.py), [`graph.py`](../src/tiny_rec/graph.py)), compact little-endian binary vector storage (`2,121 B/doc` at $D=384$), and standalone or inline entity edges (`POST /v1/edges`), Tiny Rec supports dense bi-encoders, sparse lexical/SPLADE weights, ColBERT token matrices, and multi-hop entity graphs simultaneously without embedding model dependencies in the serving runtime. Crucially, Tiny Rec enforces a strict boundary between the **shared catalog graph** (`graph_edges`, storing item-to-entity relationships and unpublished latent bridges) and the **actor event ledger** (`events`, `states`, `occurrences`), ensuring actor profile erasure (`DELETE /v1/profiles`) never mutates shared CSR adjacency arrays or leaks behavior across users.
2. **Pre-Scoring Authorization Isolation**: Access control (`public` pool with optional `eligibility.tags` metadata filters vs. per-request `allowlist`, intersected with live non-tombstoned documents and active actor `hide` controls) is enforced *prior* to candidate matrix multiplication, clustering, or exploration. Seeds, unpublished graph bridges, and temporary query vectors never grant visibility to restricted documents.
3. **Zero-Pretraining Cold Start, Exact Reversibility & Zero-Trace Erasure**: Rather than running synthetic startup pretraining (which we prove empirically in [§9.8](#98-negative-results-null-findings--rejected-mechanisms) merely imitates content rankings while adding latency and drift), Tiny Rec serves directly from an anisotropy-calibrated multi-interest prior on User #1, guarantees that undoing a state action restores prior profile affinities deterministically, and supports single-transaction zero-tombstone actor erasure (`DELETE /v1/profiles` / `engine.delete_profile`) across all behavioral, attribution, and trial tables.
4. **Separation of Predictive Calibration from Causal Lift**: Improved offline NDCG or held-out click/save log loss on policy-exposed cards does not establish that a recommender caused incremental user value [[26]](#ref-26), [[30]](#ref-30). Every learning component in Tiny Rec is paired with negative controls (empty profiles, cyclically rotated profiles, shuffled labels, base-rate predictors) and gated behind user-randomized Intention-to-Treat (ITT) trials requiring attested all-channel coverage.

---

## 2. Problem Formulation & Reversible Event Calculus

### 2.1 Multi-Space Catalog & Request Scope

Fix an application namespace $a$. At server timestamp $t$, the live catalog $\mathcal{D}_t$ consists of non-withdrawn documents $d \in \mathcal{D}_t$, each carrying monotonic revision $r_d \in \mathbb{Z}_{\ge 1}$, visibility $v_d \in \{\text{public}, \text{restricted}\}$, first-publication timestamp $t^{\text{pub}}_d$, categorical metadata $M_d$, and a non-empty collection of vector or relational graph blocks $\{B_{d, s}\}_{s \in \mathcal{S}_d}$ over registered spaces $\mathcal{S}$:

- **Dense space ($s \in \mathcal{S}_{\text{dense}}$, width $D_s$)**: $B_{d, s} = \{\mathbf{v}_{d,s,1}, \dots, \mathbf{v}_{d,s,m}\} \subset \mathbb{S}^{D_s - 1}$ (each facet row L2-normalized in float64 using max-abs pre-scaling $\tilde{\mathbf{x}} = \mathbf{x} / \|\mathbf{x}\|_\infty$ before casting to `<f4`).
- **Sparse space ($s \in \mathcal{S}_{\text{sparse}}$)**: $B_{d, s} = \{w_{d,s,1}, \dots, w_{d,s,m}\}$ where each facet $w : \mathcal{I} \to \mathbb{R}_{\neq 0}$ maps finite non-negative 63-bit term IDs $\mathcal{I} \subset \{0, \dots, 2^{63}-1\}$ to float32 weights.
- **Multivector space ($s \in \mathcal{S}_{\text{mv}}$, width $D_s$)**: $B_{d, s} = \{\mathbf{V}_{d,s,1}, \dots, \mathbf{V}_{d,s,m}\}$ where each facet $\mathbf{V} \in \mathbb{R}^{L \times D_s}$ ($L \ge 1$ variable across items and queries) has unit-norm rows in $\mathbb{S}^{D_s - 1}$.
- **Graph space ($s \in \mathcal{S}_{\text{graph}}$)**: Directed weighted multigraph $\mathcal{G}_s = (\mathcal{V}_s, \mathcal{E}_s, w_s)$ over vertex universe $\mathcal{V}_s = \mathcal{D}^{(s)}_t \cup \mathcal{L}_s$, uniting published participating documents $\mathcal{D}^{(s)}_t \subseteq \mathcal{D}_t$ (via inline `type: "graph"` parts or any live incident edge) with auto-interned **unpublished latent bridge vertices** $\mathcal{L}_s$ (e.g., `actor:lee`, `tag:heist`, `album:kind-of-blue`). Typed relation triples $(u, \text{rel}, v)$ ($u \neq v$) specify forward weight $w^+ \in (0, 100]$ and optional reverse weight $w^- \in [0, 100]$ ($w^- = 0$ for asymmetric links such as creator endorsements), summing additively into aggregated directed pair weight $w_s(u, v) > 0$. Withdrawing a document masks both directions of all incident edges while preserving standalone edge revisions for future republication.

For symmetric inter-document clustering and diversity geometry, each block $B_{d,s}$ also defines a single normalized representative center $\mathbf{c}_{d,s} = \text{center}(B_{d,s})$ (unit L2-normalized sum for sparse maps; unit L2-normalized row mean across all facet rows for dense and multivector blocks, falling back to the first row if opposing vectors cancel below $10^{-12}$; and for graph blocks, the unit L2-normalized sparse vector containing self-anchor $1.0$ on $d$ plus the top-64 incident neighbors weighted by Adamic-Adar degree discount $(w_s(d, v) + w_s(v, d)) / \sqrt{\ln(2 + \text{deg}_s(v))}$).

Given an actor $u \in \{\text{user}, \text{guest}\} \times \Sigma^+$, surface $\sigma$, requested slate depth $K \in \{1, \dots, 1000\}$, and host authorization scope $\mathcal{A}_t$ ($\mathcal{D}^{\text{pub}}_t \cap \mathcal{F}_{\text{tags}}$ in `public` mode—where optional `eligibility.tags` computes $\mathcal{F}_{\text{tags}} = \bigcap_{k} \bigcup_{v \in T_k} \text{postings}(k, v)$ over top-level metadata strings/arrays—or an explicit ID set in `allowlist` mode), the eligible candidate set is:

$$\mathcal{E}(u, t) = (\mathcal{A}_t \cap \mathcal{D}_t) \setminus \mathcal{H}_u(t)$$

where $\mathcal{H}_u(t) = \{d : \exists k,\; \text{state}_{u, d, k}(t) = (\text{true}, w, \text{hide}=1)\}$ denotes the actor's currently active `hide` exclusions. The authorized reference source pool is $\mathcal{U}(t) = \mathcal{A}_t \cup \mathcal{D}^{\text{pub}}_t$ (plus known latent graph hubs $\mathcal{L}_s$ for `seed_document_ids`), permitting public onboarding items—or movies outside a `tags: {"kind": "genre"}` display filter—to seed recommendations across entity types without entering $\mathcal{E}(u, t)$.

### 2.2 Three-Tier Reversible Feedback State Machine

A surface policy at revision $\rho$ maps action names $\alpha \in \mathcal{M}_\rho$ to signed utility weights $w_\alpha \in [-1, 1]$ across three formal semantic classes ([`engine.py`](../src/tiny_rec/engine.py)):

1. **Rolling 24-Hour Observations ($\text{kind}(\alpha) = \text{observation}$)**: Within windows of length $W_{\text{ev}} = 86,400\text{ s}$ anchored at window origin $t_0$ per $(a, u, \sigma, d, \alpha)$, a `presence` reducer contributes $w_\alpha$ once, while a `maximum` reducer with saturation constant $\kappa_\alpha > 0$ tracks peak fraction $f_{\text{peak}} = \max_{t_0 \le t_e < t_0 + W_{\text{ev}}} \min(1, x_e / \kappa_\alpha)$ and contributes $w_\alpha f_{\text{peak}}$. Events older than $t_0$ or failing to exceed $f_{\text{peak}}$ inside $[t_0, t_0 + W_{\text{ev}})$ are idempotently absorbed without inflating profile revisions.
2. **Monotonic Key-Shared Reversible States ($\text{kind}(\alpha) = \text{state}$)**: Multiple actions (e.g., 1–5 star ratings or `bookmark`/`unbookmark`) may target a shared state key $k_\alpha$. Updates carry integer `state_revision` $\nu \ge 1$ and Boolean `value` $b \in \{0, 1\}$. Updates with $\nu < \nu_{\text{cur}}$ are ignored; $\nu = \nu_{\text{cur}}$ with $b \neq b_{\text{cur}}$ is rejected (`409`/`rejected`); $\nu > \nu_{\text{cur}}$ atomically replaces $(b_{\text{cur}}, w_\alpha, \text{hide}_\alpha)$. Crucially, **visibility exclusion (`control: "hide"`) is orthogonal to preference valence**: a hidden purchase ($b=1, w=+1, \text{hide}=1$) removes $d$ from $\mathcal{E}(u, t)$ while keeping $d \in \mathcal{U}(t)$ with $+1.0$ positive affinity for twin items; a hidden dislike ($b=1, w=-1, \text{hide}=1$) removes $d$ while repelling twin items.
3. **Scope-Verified Outcomes ($\text{kind}(\alpha) = \text{outcome}$)**: Requires an `outcomes`-scoped bearer credential, `occurrence_id` $\omega$, monotonic `occurrence_revision`, and status $\in \{\text{confirmed}, \text{retracted}\}$.

At recommendation time $t$, per-document preference weight $W_u(d, t) \in [-1, 1]$ resolves by strict tier precedence—active `states` override confirmed `occurrences`, which override summed active 24-hour `evidence` (or the active 10-second visit scorer estimate $\hat{c}(u, d, v)$ when promoted)—so clearing a state (`value: false`) cleanly uncovers any still-active underlying implicit evidence rather than wiping history destructively:

$$W_u(d, t) = \text{clip}_{[-1, 1]}\!\left(\begin{cases}
w_{k^*} & \text{if } \exists \text{ active state } (b=1) \text{ on } d \text{ (ordered by } |w|, w, k\text{)} \\
\sum_{\omega \text{ confirmed}} w_\omega & \text{else if } \exists \text{ confirmed outcomes on } d \\
\hat{c}_{\text{logistic}}(u, d, v_{\text{last}}) \text{ or } \sum_{\alpha} e_{u,\sigma,d,\alpha}(t) & \text{otherwise (within } t - t_0 < 86,400\text{ s)}
\end{cases}\right)$$

---

## 3. Multi-Interest Geometry & Anisotropy-Calibrated Hybrid Retrieval

### 3.1 The Anisotropic Negative Collateral Failure Mode

Pretrained transformer bi-encoders (such as `granite-embedding-97m-multilingual-r2`, BERT, and RoBERTa) do not distribute embeddings isotropically over $\mathbb{S}^{D-1}$; instead, representations concentrate inside a narrow positive cone around a non-zero mean direction $\boldsymbol{\mu}$ [[11]](#ref-11), [[16]](#ref-16), [[21]](#ref-21). On our 32-document Granite 97M benchmark, completely unrelated articles exhibit median pairwise cosine similarity $\approx 0.72\text{--}0.74$.

Consider a reader with two positive hobbies $\mathbf{r}_1^+ (\text{weight } +1.0)$, $\mathbf{r}_2^+ (\text{weight } +0.8)$ and one explicit dislike $\mathbf{r}^- (\text{weight } -1.0)$. Under naive uncentered signed scoring ($S(d) = S^+(d) + \min_{r^-} w_{r^-} \cos(d, \mathbf{r}^-)$):
1. A genuinely relevant article for secondary hobby $\mathbf{r}_2^+$ has raw positive match $0.86 \times 0.8 = +0.688$, but still sits inside the shared encoder cone at $\cos(d, \mathbf{r}^-) \approx 0.76$ against the disliked item, yielding net score $0.688 - 0.760 = -0.072$.
2. Meanwhile, an *unrelated distractor* pointing mildly away from $\mathbf{r}^-$ across the cone has $\cos(d_{\text{noise}}, \mathbf{r}^-) \approx 0.64$ and positive match $\approx 0.70 \times 1.0 = 0.70$, yielding $+0.060 > -0.072$!

Uncentered negative subtraction thus rewards **anti-correlated noise** over true user hobbies—an instance of *valence blindness* and the *curse of repulsion* documented in signed-recommendation literature [[5]](#ref-5), [[13]](#ref-13). On Tiny Rec's reserved held-out test split (`evals/adaptive --split test`), this phenomenon collapsed pre-calibration `multi` greedy $\text{NDCG}@5$ to **`0.5751`** (including total `0.0000` collapse on Craft Overlap Case 11).

### 3.2 Raw Part Matching & Eligible-Cone Baseline Calibration

For candidate document $i \in \{1, \dots, N\}$ ($N = |\mathcal{E}(u, t)|$ eligible items containing space $s$) and reference vector $(q_r, w_r)$, Tiny Rec first computes the best facet match across the document's parts in space $s$:

$$\sigma^{\text{raw}}_{i, r} = \begin{cases}
\max_{\mathbf{v} \in B_{d_i, s}} \langle \mathbf{v}, \mathbf{q}_r \rangle & s \in \mathcal{S}_{\text{dense}} \\[4pt]
\max_{w \in B_{d_i, s}} \sum_{t \in \text{supp}(q_r)} q_{r, t}\, w_t & s \in \mathcal{S}_{\text{sparse}} \\[4pt]
\max_{\mathbf{V} \in B_{d_i, s}} \sum_{l=1}^{|Q_r|} \max_{m=1}^{|\mathbf{V}|} \langle \mathbf{Q}_{r, l}, \mathbf{V}_m \rangle & s \in \mathcal{S}_{\text{mv}}
\end{cases}$$

*(Implementation note: In [`vectors.py`](../src/tiny_rec/vectors.py) and [`retrieval.py`](../src/tiny_rec/retrieval.py), uniform short multivector blocks satisfying $N \cdot L_d \cdot \max(D_s, L_q) \le 10^6$ execute as a single batched 3D tensor contraction `(q @ rows).max(axis=2).sum(axis=1)`, falling back automatically to cache-friendly $128 \times 512$ tiled blocking for heterogeneous or long token matrices.)*

Raw scores are mapped into bounded unit similarity $s_{i, r} \in [0, 1]$:

$$s_{i, r} = \min\!\left(1,\; \begin{cases}
\max(0, \sigma^{\text{raw}}_{i, r}) & s \in \mathcal{S}_{\text{dense}} \\
\frac{\max(0, \sigma^{\text{raw}}_{i, r})}{1 + \max(0, \sigma^{\text{raw}}_{i, r})} & s \in \mathcal{S}_{\text{sparse}} \\
\frac{1}{|Q_r|} \max(0, \sigma^{\text{raw}}_{i, r}) & s \in \mathcal{S}_{\text{mv}}
\end{cases}\right)$$

For dense spaces with $N \ge 8$ currently authorized items, Tiny Rec removes the shared anisotropic cone offset per reference $r$ using the **30th-percentile baseline** across $\mathcal{E}(u, t)$, capped at $0.78$ so genuinely zero-centered or orthogonal synthetic spaces ($Q_{0.30} = 0$) remain untouched:

$$b_r = \min\!\left(0.78,\; Q_{0.30}\!\left(\{s_{i, r}\}_{i=1}^N\right)\right), \qquad \tilde{s}_{i, r} = \frac{\max(0, s_{i, r} - b_r)}{\max(10^{-6}, 1 - b_r)}$$

Unlike full corpus covariance whitening—which we rejected because it amplifies low-variance noise axes and distorts interpretable cosine clustering thresholds (`0.90` cluster, `0.80` interest) [[11]](#ref-11), [[16]](#ref-16)—per-query quantile baseline rescaling is invariant to stored vector fingerprints, costs $O(N)$ per batch, and maps background cone noise cleanly to $0$.

### 3.3 Streaming Temperature-Gated Multi-Interest Pooling

Given positive references $\mathcal{R}^+_s = \{(q_r, w_r) : w_r > 0\}$ in space $s$, averaging across all user interests (`sum / mass`) dilutes multi-hobby users whenever their interests span orthogonal topics (e.g., gardening + astrophotography) [[7]](#ref-7), [[8]](#ref-8), [[10]](#ref-10), [[19]](#ref-19). Conversely, pure hard-max (`max_r`) ignores corroborating support when multiple saved articles reinforce a subtopic.

Inspired by mixture-of-softmaxes routing in BACH [[10]](#ref-10), Tiny Rec combines **60% peak weighted match** with **40% local temperature-gated support** at temperature $\tau = 0.06$:

$$m_i^+ = \max_{r \in \mathcal{R}^+_s} \tilde{s}_{i, r}, \qquad g_{i, r} = w_r \exp\!\left(\frac{\tilde{s}_{i, r} - m_i^+}{\tau}\right)$$

$$P_{i, s}^+ = 0.6 \max_{r \in \mathcal{R}^+_s} (w_r \tilde{s}_{i, r}) + 0.4 \frac{\sum_{r \in \mathcal{R}^+_s} g_{i, r}\, \tilde{s}_{i, r}}{\max\!\left(1.0,\; \sum_{r \in \mathcal{R}^+_s} g_{i, r}\right)}$$

At $\tau = 0.06$, an orthogonal hobby with $\tilde{s}_{i, r'} = 0$ while $m_i^+ = 0.85$ receives gate weight $e^{-0.85/0.06} \approx 7 \times 10^{-7}$, eliminating cross-hobby dilution completely while smoothly pooling reinforcing evidence within the active interest's neighborhood (and shrinking single weak signals via the $\max(1.0, \sum g_{i,r})$ denominator floor). In [`retrieval.score`](../src/tiny_rec/retrieval.py), $P_{i, s}^+$ is accumulated in chunks of 32 references via online log-sum-exp rescaling $\exp((m^{\text{old}}_i - m^{\text{new}}_i)/\tau)$, bounding peak temporary memory regardless of reference count.

### 3.4 Collateral-Safe Asymmetric Negative Repulsion

For negative references $\mathcal{R}^-_s = \{(q_r, w_r) : w_r < 0\}$, let $\sigma^+_{i, \max} = \max_{r \in \mathcal{R}^+_s} \sigma^{\text{raw}}_{i, r}$ and $m_i^- = \max_{r \in \mathcal{R}^-_s} \tilde{s}_{i, r}$. Grounded in margin-calibrated contrastive intent retrieval (LinkedIn PAIR [[2]](#ref-2) and HN-CLIP [[9]](#ref-9)), Tiny Rec attenuates incidental negative overlap when a candidate matches a positive hobby more strongly in raw representation space, while enforcing full negative dominance whenever the item sits closer to an explicit dislike than to any positive interest:

$$\tilde{s}^{\text{eff}}_{i, r} = \begin{cases}
\tilde{s}_{i, r} & \text{if } \mathcal{R}^+_s = \emptyset \text{ or } \sigma^{\text{raw}}_{i, r} \ge \sigma^+_{i, \max} \\
\tilde{s}_{i, r} \cdot \max\!\left(0,\; \tilde{s}_{i, r} - 0.5 \max(0, m_i^+)\right) & \text{otherwise}
\end{cases}$$

$$N_{i, s}^- = \min_{r \in \mathcal{R}^-_s} \left(w_r \tilde{s}^{\text{eff}}_{i, r}\right) \in [-1, 0], \qquad P_{i, s}^{+\,\text{final}} = \begin{cases}
P_{i, s}^+ (1 - m_i^-) & \text{if } \mathcal{R}^+_s \neq \emptyset,\; \mathcal{R}^-_s \neq \emptyset,\; m_i^- > m_i^+ \\
P_{i, s}^+ & \text{otherwise}
\end{cases}$$

Thus, an exact disliked item ($\tilde{s}_{i, r} = 1, w_r = -1$) always achieves $P_{i,s}^{+\,\text{final}} = 0$ and $N_{i,s}^- = -1.0$ ($\text{score} = -1.0$), whereas a valid positive hobby item ($\tilde{s}^+ = 0.85, \tilde{s}^- = 0.30$) suffers zero collateral wipeout ($0.30 - 0.5 \times 0.85 < 0 \implies N_{i,s}^- = 0$).

### 3.5 Missing-Safe Fusion & Two-Stage Hybrid Cascade

Across active spaces $\mathcal{S}_{\text{act}}$ with positive weights $\{\alpha_s\}$, candidate $i$'s embedding prior averages **only spaces present on document $i$** ($\mathcal{S}_{\text{act}} \cap \mathcal{S}_{d_i}$), adding contextual metadata boosts $C_i = \sum_{k} \beta_k \mathbb{I}[\text{context}_k \in M_{d_i, f_k}]$ ($\sum \beta_k \le 1$) and recent-exposure fatigue adjustment $\Delta^{\text{fat}}_i = -0.35 \cdot \mathbb{I}[\text{prefer\_unseen} \land (t - t^{\text{vis}}_{u, d_i} \le T_{\text{recent}})]$:

$$\text{prior}_i = \left(\frac{\sum_{s \in \mathcal{S}_{\text{act}} \cap \mathcal{S}_{d_i}} \alpha_s\, \text{clip}_{[-1, 1]}\!\left(P_{i,s}^{+\,\text{final}} + N_{i,s}^-\right)}{\sum_{s \in \mathcal{S}_{\text{act}} \cap \mathcal{S}_{d_i}} \alpha_s}\right) + C_i + \Delta^{\text{fat}}_i$$

When `retrieval_mode == "cascade"` and $N > B = \max(64, K)$ with both cheap ($\mathcal{S}_{\text{cheap}} = \mathcal{S}_{\text{dense}} \cup \mathcal{S}_{\text{sparse}} \cup \mathcal{S}_{\text{graph}}$) and expensive late-interaction ($\mathcal{S}_{\text{mv}}$) spaces active, Stage 1 scores only cheap spaces and forms the reranking union:

$$\mathcal{C}_{\text{rerank}} = \text{Top}_B(\text{prelim}) \;\cup\; \text{Shortlist}_B(\text{prelim}) \;\cup\; \bigcup_{s \in \mathcal{S}_{\text{cheap}}} \text{Top}_B(P_{\cdot, s}^{+\,\text{final}} + N_{\cdot, s}^-) \;\cup\; \{i : \mathcal{S}_{d_i} \cap \mathcal{S}_{\text{cheap}} = \emptyset\}$$

Exact ColBERT MaxSim executes solely on $\mathcal{C}_{\text{rerank}}$. When an adaptive VW model expands a dense-first surface with admitted non-dense spaces (`retrieval.expand`), each admitted space independently proposes up to $B_{\text{exp}} = \max(1, \lfloor B / 4 \rfloor)$ candidates (using precomputed mean-pooled centers $\mathbf{c}_{d, s} \cdot \bar{\mathbf{q}}_r$ in cascade mode to propose late-interaction candidates before running exact MaxSim on the union), reducing merged pool size from $172$ to $\approx 92$ items at $B=64$ while preserving recall.

### 3.6 Radial-Norm-Calibrated `float16` Storage, Exact $O(N)$ Cone Selection & Multi-Interest `SphericalIVF`

Scaling columnar retrieval from $10^4$ to $10^6+$ items per shard without memory bloat or external C++/Rust ANN dependencies requires three geometric optimizations in [`retrieval.py`](../src/tiny_rec/retrieval.py):

1. **Radial-vs-Angular Decomposition of Half-Precision Unit Vectors (`float16 + inv_norm`)**:
   Casting an L2-normalized vector $\mathbf{v} \in \mathbb{S}^{D-1}$ directly to IEEE-754 half precision $\hat{\mathbf{v}}_{16} = \text{fp16}(\mathbf{v})$ introduces correlated coordinate rounding whose **radial norm drift** $|\|\hat{\mathbf{v}}_{16}\|_2 - 1|$ is *first-order* in machine epsilon ($\approx 3.5 \times 10^{-4}$ on uniform rows at $D = 3072$), violating exact self-similarity ($\langle \hat{\mathbf{v}}_{16}, \mathbf{v} \rangle < 1 - 10^{-5}$). By contrast, the **directional angular error** $\Delta \mathbf{v}_\perp$ orthogonal to $\mathbf{v}$ affects cosine similarity only at *second order* ($1 - \cos\theta \approx \frac{1}{2}\|\Delta \mathbf{v}_\perp\|_2^2 \sim 10^{-7}$). Tiny Rec keeps canonical `<f4` vectors on disk while storing `<f2` matrices in memory paired with one precomputed `<f4` inverse norm per row:
   $$\rho_i = \left\|\text{fp32}(\hat{\mathbf{v}}_{16, i})\right\|_2^{-1}, \qquad \langle \tilde{\mathbf{v}}_i, \mathbf{q}_r \rangle = \rho_i \left\langle \text{fp32}(\hat{\mathbf{v}}_{16, i}),\; \mathbf{q}_r \right\rangle$$
   Upcasting `8,192`-row slabs inside L2 cache cuts dense and multivector RAM by **$49.7\%$** (`772 B` vs. `1,536 B` at $D=384$), bounds self-cosine error below $1.8 \times 10^{-7}$ across $D \in [1, 3072]$, and achieves **`0.0000` $\text{NDCG}@5$ difference** across every offline quality suite (`cases`, `hybrid`, `adaptive` validation and test). Sparse spaces similarly replace Python `dict` rows and tuple postings (`20.8×` heap bloat) with flat CSR/CSC arrays (`SparseIndex`).
2. **0-ULP $O(N)$ Histogram-Refined Cone Quantile & Tie-Exact Introselect**:
   At $N = 250,000$ and $B = 16$, generic `np.quantile` costs $2.5\times$ more wall time than multi-threaded BLAS `SGEMM`. For $N > 16,384$, `_cone_baseline_30` maps $s_{i, r} \in [0, 1]$ monotonically into $2048$ uniform bins over $[0, 0.785)$, locates the exact bucket(s) straddling order statistics $\lfloor 0.30(N-1) \rfloor$ and $\lceil 0.30(N-1) \rceil$ via `bincount` prefix sums, and partitions only the $\approx N / 2048$ values inside those buckets—returning the **0-ULP identical** capped linear quantile in $O(N)$ time. Likewise, `_top_k_stable` pairs linear `partition` threshold selection with stable prefix extraction on threshold ties, preserving exact permutation tie-breaking even on all-zero cold-start priors.
3. **Zero-Duplication Multi-Interest & Dislike-Safe `SphericalIVF` (`IVF-Flat`)**:
   For single-part dense spaces with $M \ge M_{\text{IVF}}$ (default $150,000$), deterministic 12-iteration spherical k-means trains $K = \min(2048, \max(32, \lfloor\sqrt{M}\rfloor))$ unit centroids on a strided sample and cycle-permutes `DenseIndex.matrix` **in-place** in $\le 8\text{ MiB}$ tiles (`< 1.5%` index RAM overhead, zero vector duplication). During `cascade` retrieval, four invariants prevent standard ANN failure modes in multi-interest feeds:
   - *Unbiased Global Cone Sketch*: $b_r$ is estimated on a pre-indexed `4,096`-row document-order uniform eligible sketch (`sketch_pos`), avoiding the upward quantile bias of top-cluster scores.
   - *Independent Per-Hobby Probing*: Each positive reference $r \in \mathcal{R}^+$ independently selects its nearest $\max(24, \lceil 0.08 K \rceil)$ centroids so minority hobbies are never starved by dominant interests.
   - *Explicit Dislike Neighborhood Probing*: Each negative reference $r \in \mathcal{R}^-$ probes its nearest $\max(12, \lfloor\text{depth}/2\rfloor)$ centroids (plus distant centroids when $\mathcal{R}^+ = \emptyset$) so disliked twins always receive their exact negative penalty rather than defaulting to $0$ in unprobed lists.
   - *Discovery Reserve & Selectivity Expansion*: Background strided lists supply `unexpected` MMR discovery candidates, and probe depth doubles automatically under selective `allowlist`s until meeting target pool coverage. Setting `retrieval_mode: "exact"` (or narrow allowlists) always executes exhaustive scoring.

### 3.7 Multi-Hop Relational Graph Retrieval (`ACL-RPPR`) & Bridge Provenance

Vector similarity alone cannot traverse discrete relational chains—such as recommending a noir thriller sharing a cinematographer with two liked sci-fi films (`2` hops via unpublished `cinematographer:*`), recommending emergent `tag:*` documents reinforced across 10 onboarding movies (`1–3` hops), or walking `Track → Album → Artist → Sibling Album → Track` hierarchies (`4` hops). Yet naive uniform $K$-hop expansion ($K \ge 3$) or un-truncated message passing suffers two fatal pathologies on power-law catalogs: (i) **super-hub hairball blowup and over-smoothing** [[35]](#ref-35), [[36]](#ref-36), where touching a single broad hub (`Genre:Drama` or a 300-track compilation) floods the entire giant component with popularity-biased noise; and (ii) **offline GNN staleness**, where precomputed LightGCN/PinSage embeddings [[36]](#ref-36) require batch retraining on edge edits and entangle cross-user history with catalog state.

Tiny Rec resolves both failure modes with a **Dual-Channel Degree-Debiased Andersen–Chung–Lang Forward-Push (`ACL-RPPR`)** kernel ([`graph_walk.py`](../src/tiny_rec/graph_walk.py), [`graph.py`](../src/tiny_rec/graph.py)) inspired by local Personalized PageRank partitioning [[33]](#ref-33), PPRGo [[34]](#ref-34), Pixie [[31]](#ref-31), GraphJet [[37]](#ref-37), $\text{RP}^3\beta$ popularity discounting [[35]](#ref-35), and signed structural balance in SGCN [[38]](#ref-38):

1. **Level-Synchronous Dual-Channel Forward-Push & Reinforced Path Convergence**:
   Positive ($\mathcal{R}^+_s$) and negative ($\mathcal{R}^-_s$) references execute independent walks with teleport probability $\alpha = 0.30$, degree-scaled push threshold $\varepsilon = 1.5 \times 10^{-4}$, and maximum depth $K_{\max} = 6$. Initial seed mass normalizes within each sign channel to $r_\pm^{(0)}(u) = \sum_{(u, w) \in \mathcal{R}^\pm_s} |w| / Z_\pm$ ($Z_\pm = \sum_{(v, w) \in \mathcal{R}^\pm_s} |w|$; ephemeral `seed_vectors` graph anchors inject $(1 - \alpha)|w_q|/Z_\pm$ directly into Hop 1 proportional to their supplied target weights without mutating $\mathcal{G}_s$). At level $h \in \{0, \dots, K_{\max}-1\}$, the active push frontier is:
   $$\mathcal{F}^{(h)}_\pm = \left\{u \in \mathcal{V}_s : w_{\text{out}}(u) > 0 \;\land\; r_\pm^{(h)}(u) \ge \varepsilon\, w_{\text{out}}(u)\right\}$$
   Each admitted vertex $u \in \widetilde{\mathcal{F}}^{(h)}_\pm$ scatters $(1 - \alpha)\, r_\pm^{(h)}(u)\, \frac{w_s(u, v)}{w_{\text{out}}(u)}$ to out-neighbors $v \in \mathcal{N}^+_s(u)$ (`reverse_weight = 0` prevents backward flow from inbound spam edges). Crucially, all deliveries arriving at $v$ across level $h$ are **merged via sort-reduce (`np.lexsort` + `np.add.reduceat`) before testing $r_\pm^{(h+1)}(v) \ge \varepsilon\, w_{\text{out}}(v)$**: a generic super-hub ($w_{\text{out}} = 5{,}000$) touched by 1 of 10 seeds receives $r^{(1)} \approx 0.07 < 0.75 = \varepsilon w_{\text{out}}$ and **halts immediately at Hop 1**, whereas a specific niche tag or director ($w_{\text{out}} = 25$) reinforced by 4 of 10 seeds accumulates $r^{(1)} \approx 0.28 \ge 0.00375$ and continues pushing 3–6 hops deep.
2. **Cardinality-Guarded `MAX_WALK_EDGES = 16,384` Physical Work & Scratch Bound**:
   Because $\varepsilon\, w_{\text{out}}(u)$ scales with *weighted* out-degree rather than *neighbor count* $\text{card\_out}(u) = |\mathcal{N}^+_s(u)|$, sub-unit edge weights ($w = 0.001$ across a $100{,}000$-leaf star, where $w_{\text{out}} = 100 \implies \varepsilon w_{\text{out}} = 0.015 \ll 1.0$) would otherwise pass the push gate and allocate megabytes of temporary arrays. Before allocating any edge buffer, `_budget` enforces a hard budget $B_{\text{edges}} = 16{,}384$ physical edge expansions per sign across all 6 hops: if $\sum_{u \in \mathcal{F}^{(h)}} \text{card\_out}(u) > B_{\text{rem}}$, neighborhoods exceeding $B_{\text{rem}}$ are skipped and remaining vertices are admitted whole in descending order of cardinality-guarded push density:
   $$\pi(u) = \frac{r^{(h)}(u)}{\max\!\left(w_{\text{out}}(u),\; \text{card\_out}(u)\right)}$$
   breaking exact ties lexically by canonical vertex string ID `index.identifier(u)` so walk results stay invariant across Base/Delta signed-code compactions.
3. **Hop-0 Exclusion, $\text{RP}^3\beta$ Popularity Debiasing & Quartile Self-Calibration**:
   Accumulating $\alpha$ across post-scatter levels $h \in \{1, \dots, K_{\max}\}$ counts halted hubs and final-level arrivals once while excluding $h = 0$ self-mass (so seeds score $> 0$ only when reinforced by graph paths), followed by positive in-degree discounting at $\beta = 0.35$ [[35]](#ref-35):
   $$p_\pm(v) = \alpha \sum_{h=1}^{K_{\max}} r_\pm^{(h)}(v), \qquad \tilde{p}_\pm(v) = \frac{p_\pm(v)}{\max\!\left(1,\; w_{\text{in}}(v)^\beta\right)}$$
   Because PPR scores decay geometrically across hops ($\sim 10^{-4}\text{--}10^{-1}$), Tiny Rec self-calibrates the saturation knee over reached eligible candidates via the 75th percentile $\kappa_+ = \max(10^{-6}, Q_{0.75}(\{\tilde{p}_+(d_i) > 0\}))$ (falling back to $Q_{0.75}(\{\tilde{p}_- > 0\})$ when $\mathcal{R}^+_s = \emptyset$):
   $$P^+_{i, s} = \frac{\tilde{p}_+(d_i)}{\kappa_+ + \tilde{p}_+(d_i)} \in [0, 1)$$
   Negative graph mass $\tilde{p}_-(d_i) / (\kappa_+ + \tilde{p}_-(d_i))$ passes through the same collateral-safe margin gate (§3.4), ensuring that disliking an actor repels that actor's other films (`prior < 0`) without zeroing out an overlapping favorite genre.
4. **Multi-Hop-First Bridge Provenance (`via_document_id`)**:
   In the positive channel, hop-0 direct deliveries tag `via = source` but clamp their carry-forward priority to $0^+$ after merge; hop-1 deliveries from non-seed bridges tag `via = bridge` with positive delivery mass (while hop-1 re-expansions of seeds emit `NO_VIA`); and hops $h \ge 2$ propagate the winning upstream bridge `via[u]` iff `best[u] > 0`. Consequently, **any valid multi-hop non-seed bridge strictly outranks a direct 1-hop seed fallback**, breaking equal-mass ties lexically by `index.identifier`.
5. **Signed-Code `Base + Delta` CSR Overlays, Sparse `Signal.members` Readout & `SphericalIVF ∪ Graph` Cascade**:
   - *Compact CSR + Exact Degree Recovery*: `GraphIndex` stores `indptr: int32[V+1]`, `targets: int32[E]`, `weights: float16|float32[E]` (`~84 B/doc` at 12 edges/doc), `w_out`/`w_in: float32[V]`, and a `rounded` bitmask tracking `<f2`-quantized rows. `CompositeGraphIndex` overlays live mutations across signed `int32` vertex codes (`>= 0` Base docs and Base latent hubs; `< 0` Delta docs `~d` and new Delta latent hubs) without copying Base CSR until `> max(2048, |E_base| // 20)` edge changes accumulate, reloading exact SQLite weights whenever an edit mutates a `rounded` Base row to prevent float32 catastrophic cancellation.
   - *Sparse `Signal.members` Readout*: When $> 1{,}024$ eligible documents participate in $\mathcal{G}_s$, `Signal` allocates score and `via` arrays **only for the $R \ll N$ reached eligible positions** (storing `members = n_elig` as a single integer under full participation, or sorted `int32` participant indices under partial coverage). Unreached participants still contribute measured `0.0`s to $\mathcal{S}_{\text{act}} \cap \mathcal{S}_{d_i}$ in §3.5 without allocating $O(N)$ zero buffers (`40 MiB → 103 KiB` at $10^6$ items).
   - *Two-Stage `SphericalIVF ∪ Graph` Exact Backfill*: When one single-part dense space ($M \ge M_{\text{IVF}}$) is combined with active or adaptive-shadow graph spaces in `cascade` mode, graph walks run first (`< 1 ms`) and union every reached eligible dense row into `SphericalIVF`'s probe list (`extra_eligible_rows`). Every `Graph_reached \ IVF_probed` discovery receives its **exact** `<f2 + inv_norm` dense cosine, cone-sketch calibration, and dislike repulsion (`2e-6` agreement with exhaustive mode at `250k` items), preserving $O(\sqrt{N})$ sub-linear dense scaling (`11.1%` rows scored at `1M` docs + `6M` edges).

---

## 4. Two-Timescale Medoid Profile Compression & Implicit Visit Scoring

### 4.1 Active-Time-Anchored Two-Timescale Medoid Compression

Without history compression, scoring $N$ documents against $H$ historical user saves scales as $O(N \cdot H \cdot D)$ and allows 60 repetitive saves in an old hobby to drown out 2 recent saves in a newly discovered interest. Following industrial two-timescale architectures at Pinterest (`PinnerSage` [[19]](#ref-19), Fan et al. [[17]](#ref-17)) and Baidu (`MuSeR` [[6]](#ref-6)), [`engine._compress_positives`](../src/tiny_rec/engine.py) partitions positive history $\mathcal{P}^+_u = \{(d, w) : W_u(d, t) > 0 \land d \in \mathcal{U}(t)\}$ whenever $|\mathcal{P}^+_u| > 6$:

1. **Active-Engagement Clock Anchor**: Let $t_{\text{act}}(d)$ be the actor's most recent **non-display** (`action != "$visible"`) effective event timestamp on document $d$. We anchor age calculations at:
   $$t^*_u = \min\!\left(t,\; \max_{d \in \mathcal{P}^+_u} t_{\text{act}}(d)\right)$$
   Anchoring to $t^*_u$ rather than wall-clock $t$ (and ignoring passive `$visible` impressions) guarantees two crucial properties verified in [`test_release_readiness.py`](../tests/test_release_readiness.py): (i) a reader who saves 7 hobbies on Monday and returns offline on Friday suffers **zero artificial decay during absence**; and (ii) passively scrolling past an old card without interacting cannot refresh its recency clock ahead of an active save.
2. **Immediate Full-Resolution Window (`recent_keep = 6`)**: Ordering $\mathcal{P}^+_u$ by $(-t_{\text{act}}(d), -w_d, d)$, up to $6$ items with active age $\Delta t_d = \max(0, t^*_u - t_{\text{act}}(d)) \le 24\text{ h}$ retain exact weight $w_d$ and full multi-part representations.
3. **Asymptotically Decayed Long-Term Medoids (`max_medoids = 10`)**: Remaining older items decay with a 7-day half-life timescale ($\lambda = 7 \times 86,400\text{ s}$) toward a `0.35` long-term floor:
   $$w^{\text{dec}}_d = w_d \cdot \begin{cases} 1.0 & \Delta t_d \le 24\text{ h} \\ 0.35 + 0.65 \exp\!\left(-\frac{\Delta t_d - 24\text{ h}}{\lambda}\right) & \Delta t_d > 24\text{ h} \end{cases}$$
   Items cluster greedily at symmetric center cosine $\ge 0.85$ into at most $M = 10$ clusters. Within each cluster $C_m$, rather than averaging vectors into an out-of-distribution centroid (which violates multi-part/sparse geometry), Tiny Rec selects the **true catalog medoid** among the top-8 strongest/most-recent cluster members in $O(1)$ comparisons:
   $$d^*_m = \arg\max_{d \in C_m[:8]} \sum_{d' \in C_m[:8]} \text{sim}(\mathbf{c}_d, \mathbf{c}_{d'}), \qquad w^*_m = \max_{(d, w^{\text{dec}}) \in C_m} w^{\text{dec}}$$

Positive retrieval complexity is thereby strictly bounded to $|\mathcal{R}^+| \le 16 + |\text{seeds}|$, while explicit negative dislikes ($W_u(d, t) < 0$) remain uncompressed so specific exclusions never blur.

### 4.2 Leak-Free 10-Second Implicit Visit Scorer (`learning.py`)

Implicit behavioral sequences (opens, scroll depth, visible dwell time) are confounded by document length, session interruption, and curiosity on unsatisfactory items—a challenge formalized in YouTube Shorts' Factorized Latent Value Model (FLVM [[23]](#ref-23)) and watch-time duration-bias studies [[24]](#ref-24).

In [`learning.py`](../src/tiny_rec/learning.py), Tiny Rec groups observation events by explicit `visit_id` (or unambiguous `impression_token`) in **strict server receipt order** so tomorrow's late-arriving visits can never retroactively mutate yesterday's feature snapshots [[25]](#ref-25). Anchored at the first observation $f_0$ of visit $v$, the feature cutoff is $t_{\text{cut}} = t_{\text{occ}}(f_0) + 10\text{ s}$ (`CUTOFF_SECONDS = 10`, schema `visit-at-10s-v1`). Only observations satisfying **both** $t_{\text{occ}}(f) \in [t_{\text{occ}}(f_0), t_{\text{cut}}]$ and $t_{\text{recv}}(f) \le t_{\text{cut}}$ contribute to the feature vector $\mathbf{x}_v$ (`doc_log_length` $= \ln(1 + L_d)$, `distinct_actions`, per-action peak value and binary presence, and string `context` fields).

Labels mature at $t_{\text{hor}} = t_{\text{cut}} + W_{\text{obj}}$ strictly on intervals covered in `coverage`, excluding visits where the actor already held the target state at $t_{\text{cut}}$ (`acquisitions(...) is None`). To prevent hyper-active users from dominating shared parameters, L2-regularized logistic regression ($C = 1.0$, standardized without mean centering for sparsity) weights each visit of actor $u$ (who has $n_u$ training visits) by:

$$\omega_u = \min\!\left(1.0,\; \frac{\text{median}_{u'}(n_{u'})}{n_u}\right)$$

At serving time, predicted probability $\hat{p}_v = \sigma(\beta_0 + \boldsymbol{\beta}^\top \mathbf{x}_v)$ maps to a bounded, base-rate-centered signed preference weight:

$$\hat{c}_{\text{logistic}}(v) = w_{\text{obj}} \cdot \text{clip}_{[-1, 1]}\!\left(2(\hat{p}_v - \bar{p}_{\text{train}})\right)$$

centering neutral behavior at $0$ and ensuring that predicting a negative objective ($w_{\text{obj}} < 0$, e.g., bounce or complaint) *reduces* rather than increases item affinity.

---

## 5. Constrained Slate Selection, Plausible-Rival Masks & Exact Propensities

### 5.1 Deterministic Leader Clustering & Per-Interest Shortlist Quotas

Given eligible documents $\mathcal{E}(u, t)$ in deterministic ID order, [`feed.clusters`](../src/tiny_rec/feed.py) assigns explicit metadata groups `tag:<M[cluster_field]>` first and partitions remaining items via greedy single-pass cosine leader clustering (`spaces-cosine-v2`) at threshold $\theta_{\text{sim}}$ (default `0.90`). Dense comparisons run in blocks of up to 512 documents. Each document can join only an earlier leader. When rounding could affect the cutoff or the winning leader, the engine repeats the original matrix-vector comparison. Ties go to the earliest leader. The engine persists each partition in `feed_inventories` as a full snapshot or a set of changes to a shared public snapshot.

When truncating $\mathcal{E}(u, t)$ to shortlist budget $B = \max(64, K)$ ([`ranking._pool`](../src/tiny_rec/ranking.py)), naive top-$B$ score truncation suffers **minority-hobby starvation**: if primary hobby $A$ (weight `1.0`) matches 70 items across 6 sub-clusters while secondary hobby $B$ (weight `0.70`) matches 2 items, all 64 shortlist slots fill with hobby $A$ before slot selection even begins! Grounded in non-redundant multi-interest quota dispatch (`SetMIR` [[8]](#ref-8), Fan et al. [[17]](#ref-17)), Tiny Rec prepends three reservation tiers before taking top remaining scores:
1. **Per-Interest Representatives (`interest_reps`)**: When $|\mathcal{I}_u| > 1$, reserves the highest-scoring item matching each active positive interest $g \in \mathcal{I}_u$ (at $\ge \theta_{\text{int}} = 0.80$, or best positive cosine fallback).
2. **Novel Discovery Candidates**: Reserves up to $K_{\text{disc}} = \lfloor K \cdot \eta_{\text{exp}} + 0.5 \rfloor$ (`exploration` $\eta_{\text{exp}} = 0.20$) unseen, uninteracted, `unexpected` items ($\text{sim}(d, \mathcal{I}_u) < \theta_{\text{int}}$).
3. **Distinct Cluster Leaders**: When `diverse: true`, reserves up to $K$ distinct cluster leaders.

### 5.2 Sequential Slot Masks, Slot-0 Protection & MMR Discovery

Across positions $j = 0, \dots, K' - 1$ ($K' \le K$), [`feed.choose_mask`](../src/tiny_rec/feed.py) narrows remaining shortlist indices $\Omega_j$ through a hierarchy of non-empty fallbacks:
1. **Round-Robin Cluster Minimum**: $\Omega^{(1)}_j = \{i \in \Omega_j : \text{used}[c_i] = \min_{l \in \Omega_j} \text{used}[c_l]\}$.
2. **Anti-Adjacency & Cross-Cluster Deduplication**: Prefer $c_i \neq c_{\text{prev}}$, then prefer $\max_{s < j} \text{sim}(d_i, d_{a_s}) < \theta_{\text{sim}}$ (catching duplicate content across distinct host tags or cluster boundaries).
3. **Unseen Preference**: When `prefer_unseen: true`, prefer completely unknown items ($\notin \text{seeds} \cup \text{interacted} \cup \text{seen}$), then unshown items ($\notin \text{seen}$).
4. **Familiar vs. Discovery Slot Intent**: Let $r_j = K' - j$ be remaining slots and $w_j$ remaining discovery quota:
   - If familiar matches ($\text{interests}_i \neq \emptyset$) exist in the feasible set and $r_j > w_j$ (with $\eta_{\text{exp}} > 0$), slot intent is `"interest"`.
   - Else if $w_j > 0$ and **either** $r_j \le w_j$ **or** familiar items existed somewhere in the pool (`has_familiar`), and unseen `unexpected` items exist, slot intent is `"discovery"` with **Maximal Marginal Relevance (MMR)** utility [[4]](#ref-4):
     $$u^{\text{MMR}}_i = u_i - 0.20 \max\!\left(0,\; \max_{s < j} \text{sim}(d_i, d_{a_s})\right)$$
     *(Note the `slots_left <= wanted or has_familiar` guard: on an exact alphanumeric SKU query whose top dense cosine is `0.77 < 0.80`, `has_familiar` is `False` while $r_0 = 5 > w_0 = 1$, preventing Slot 0 from prematurely firing a `"discovery"` draw over the exact SKU match!)*
   - Otherwise, slot intent falls back to `"rank"`.

### 5.3 Plausible-Rival Mask Pruning & Counterfactual Propensities

Under Tiny Rec's $\epsilon$-greedy Plackett-Luce contract ($\epsilon = 0.15$), drawing uniformly over an unpruned 64-item mask injects at least one random tail draw into $1 - 0.85^5 = 55.6\%$ of 5-item slates and creates $1 / (0.15 / 60) = 400\times$ inverse-propensity variance spikes during VW CCB training. Conversely, setting $\epsilon = 0$ destroys counterfactual action support ($p_j = 1$), rendering bandit recovery from a misspecified prior impossible ([§9.6](#96-position-debiasing-responsiveness--wrong-prior-bandit-recovery)).

[`feed._plausible_mask`](../src/tiny_rec/feed.py) resolves this dilemma by pruning feasible set $M_j$ before sampling:
1. Exclude explicitly disliked candidates ($\text{prior}_i < 0$) whenever $\{i \in M_j : \text{prior}_i \ge 0\} \neq \emptyset$.
2. If $|M_j| > m_{\min}$ ($m_{\min} = 3$) and $u^*_j = \max_{i \in M_j} u_i > 0$, retain rivals within utility margin $\delta = 0.25$ of $u^*_j$ ($\{i \in M_j : u_i \ge u^*_j - 0.25\}$), or the top $m_{\min} = 3$ candidates if fewer than 3 lie within $\delta$.

Sampling from the pruned mask $\widetilde{M}_j$ selects $a^*_j = \arg\max_{i \in \widetilde{M}_j} (u_i, \text{prior}_i)$ with probability $1 - \epsilon + \frac{\epsilon}{|\widetilde{M}_j|}$ and each rival $i \in \widetilde{M}_j \setminus \{a^*_j\}$ with probability $\frac{\epsilon}{|\widetilde{M}_j|}$, logging exact conditional propensity $\pi_0(a_j \mid x, a_{<j})$, Shannon entropy $H_j = -\sum_{i \in \widetilde{M}_j} \pi_{0,i} \log_2 \pi_{0,i}$, and hex bitset $\text{support}_j = \sum_{i \in \widetilde{M}_j} 2^i$. Under sequential selection without replacement [[12]](#ref-12), [[22]](#ref-22), any target policy $\pi_1$ supported on $\widetilde{M}_j$ admits exact ordered-slate importance weights:

$$w(\tau) = \prod_{j=0}^{K'-1} \frac{\pi_1(a_j \mid x, a_{<j})}{\pi_0(a_j \mid x, a_{<j})}, \qquad \hat{V}_{\text{DR}}(\pi_1) = \frac{1}{N} \sum_{n=1}^N \left[\hat{v}_{\pi_1}(x_n) + w(\tau_n)\!\left(R(\tau_n) - \hat{q}_{\pi_0}(x_n, \tau_n)\right)\right]$$

---

## 6. Small-Sample Vowpal Wabbit Learning & Linear-PAL Position Debiasing

Tiny Rec integrates `vowpalwabbit==9.11.9` across two distinct paradigms:
1. **Conditional Contextual Bandit (`ccb`)**: `--ccb_explore_adf --epsilon 0.15 -b 16 -q sm -q sr --l2 <step_scaled>`, conditioning each slot draw on shared context `|s`, action prior `|a`, bounded categorical metadata `|m` ($\le 24$ BLAKE2s-hashed tags of length $\le 64$), and per-space retrieval signals `|r` (`feature_version = 2`), converting observed binary/signed slot rewards $r \in [-1, 1]$ to VW costs $c = (1 - r)/2$ while passing unlabeled intermediate slots (`reward is None`) as unconstrained prefix actions `ccb slot <action> |` so subsequent labeled slots condition on the true displayed prefix.
2. **Supervised Action Predictors (`signals` & `personal`, `serializer = 2`)**: Fits logistic link predictors (`--loss_function logistic --link logistic -b 20 -q sr`) estimating $P(Y = 1 \mid x, d, \text{visible})$ on covered displays ($\le 20$ latest usable decisions per actor).

### 6.1 Diagnosing One-Pass Online SGD Failures on Small Ledgers

In our initial `0.2.0` MovieLens study (`20261213_221716-vw-signals`), one-pass unregularized VW (`serializer = 1`) beat the calibrated prior on validation (`0.5975` vs. `0.6127`) but **lost to the calibrated prior on the single-touch final test split** (`0.5806` vs. `0.5776`, with `personal` overfitting severely to `0.6029`). Granular error analysis uncovered four root causes:
1. **No Prior Anchor**: Fitting per-space slopes from zero forced small samples (20–200 decisions) to re-learn global positivity from scratch; additionally, label-order permutations shifted the unregularized SGD intercept on constant-feature negative controls.
2. **Additive Logit Overconfidence Under Cross-Space Disagreement**: On the three worst MovieLens test errors, strong `genre` and `community` signals coincided with zero `decade` match; additive linear terms predicted $\approx 83\%$ positive probability on films that all failed to reach 4 stars.
3. **Per-Update L2 Scaling in VW**: Vowpal Wabbit applies `--l2` shrinkage *per `ws.learn()` example update*, meaning a fixed `--l2` hyperparameter either under-regularizes 60-example app ledgers or over-shrinks 10,000-example multi-pass fits.
4. **Top-Slot Examination Shortcut Learning**: Cards placed at Slot 0 by the prior enjoy higher viewport examination than cards at Slot 3; an un-debiased predictor conflates slot examination with intrinsic item quality [[15]](#ref-15), [[20]](#ref-20).

### 6.2 Residual-Anchored Concordance Features & Total-Step-Scaled L2

Grounded in NeurIPS '26 LAPE residual calibration [[3]](#ref-3) (anchoring on a stable global predictor and regularizing local feature-space refinements toward zero), `signals.py` (`serializer = 2`) parameterizes the log-odds across four namespaces:

$$\text{logit}(u, x, d, j) = \underbrace{\mathbf{w}_s^\top \phi_s(x) + \mathbf{w}_r^\top \phi_r(d) + \mathbf{w}_{sr}^\top (\phi_s(x) \otimes \phi_r(d))}_{\text{Shared Context } |s \text{ \& Residual Retrieval } |r} + \underbrace{\mathbf{w}_u^\top \left(\gamma_{\text{pers}}\, \phi_{u \times s}(u, d)\right)}_{\text{Reader Crosses } |u} + \underbrace{b_{\text{pos}}(j)}_{\text{Linear-PAL } |b}$$

- **Residual Anchor & Cross-Space Concordance (`|r`)**: Alongside each space $s$'s presence indicator, `similarity`, `positive`, and `negative` values, `|r` includes the fused `prior` as a global anchor plus four bounded cross-space agreement summaries (when $|\mathcal{S}_d \cap \mathcal{S}_{\text{model}}| \ge 2$): minimum similarity $\min_s \text{sim}_s$, cross-space dispersion $\max_s \text{sim}_s - \min_s \text{sim}_s$, minimum net signed score $\min_s (\text{pos}_s + \text{neg}_s)$, and space coverage fraction $|\mathcal{S}_d \cap \mathcal{S}_{\text{model}}| / |\mathcal{S}_{\text{model}}|$.
- **Hierarchical Reader Shrinkage & Allowlisted De-Personalization (`|u`)**: In `personal` mode, actor-by-space interaction features `SHA256(["actor-space", actor, space])[:16]` are scaled by $\gamma_{\text{pers}} = 0.22$ (`PERSONAL_SCALE = 0.22`). Under shared L2 penalty $\lambda_2$, scaling feature magnitude by $\gamma$ induces an effective ridge penalty $\lambda_2 / \gamma^2 \approx 20.7\times$ stronger on idiosyncratic reader slopes than on shared space weights! Both automatic ($\ge 10$ prior eligible decisions) and manually trained (`reader_allowlist`) `personal` models record admitted actors in `personal_readers`: unlisted or erased actors fall back to `shared_version` on automatic models—or omit additive `|u` terms at serve time on manual models (evaluating the exact shared `|s + |r + |s×|r` submodel without 20-bit VW hash-collision noise while keeping `SHA-256(model)` invariant for causal audits).
- **Multi-Pass Deterministic Shuffles & Step-Scaled L2**: Training executes $E = 6$ passes when $N_{\text{rows}} < 500$ (else $E = 4$ passes) with seeded epoch shuffles (`random.Random(17)`) and total-step-normalized L2 penalty:
  $$\lambda_2 = \frac{0.02}{\max(100,\; N_{\text{rows}} \cdot E)}$$
  keeping cumulative L2 weight decay invariant across ledger sizes from $10^2$ to $10^5$ rows.

### 6.3 Linear-PAL Display-Position Debiasing

Rather than reweighting supervised clicks by inverse display propensities $1/p_i$ (which explodes small-sample gradient variance [[14]](#ref-14), [[18]](#ref-18)), Tiny Rec adopts **Position-bias Aware Learning in Linear form (`Linear-PAL`)** [[15]](#ref-15), [[20]](#ref-20):
- **During Offline Training**: Cards displayed at slot index $j > 0$ append namespace `|b log_pos:ln(1+j) slot_min(j,8)` (with no quadratic `-q` cross against `|r` or `|s`). Slot $j = 0$ emits **no** `|b` features, establishing Slot 0 as the unattenuated reference examination level.
- **At Serving Time**: `signals.score_pool` evaluates every candidate at default `position = 0` (omitting `|b`), ranking candidates by intrinsic counterfactual Slot-0 conversion probability $w_{\text{obj}} (\hat{p}(u, x, d, j=0) - \bar{p}_{\text{train}})$ at **zero extra inference compute**.

---

## 7. Autonomous Closed-Loop Validation & Guardrailed Randomized Trials

A major hazard in self-updating recommender systems is silent feedback-loop degradation. Tiny Rec's autonomous dense-first learner ([`routing.py`](../src/tiny_rec/routing.py), [`validation.py`](../src/tiny_rec/validation.py), [`adaptive.py`](../src/tiny_rec/adaptive.py), [`rollout.py`](../src/tiny_rec/rollout.py), [`trial.py`](../src/tiny_rec/trial.py)) enforces a two-barrier promotion protocol:

### Barrier 1: Leak-Free Out-of-Time Screening & Leave-One-Space-Out Admission

1. **Zero-Bias Shadow Telemetry**: While serving dense-first (`strategy == "dense"`), `routing.shadow` measures non-dense spaces *after* the slot draw completes (deterministically subsampling 64 slots if `limit > 64`) and writes them to `shadow_signals`, guaranteeing non-dense features cannot bias their own initial logging distribution.
2. **Strict As-Of Cutoff Reconstruction**: Let $t_{\text{split}} = \max(\text{last\_fit},\; \text{nextafter}(t_{N - \max(100, \lfloor N/4 \rfloor)}, -\infty))$. Training examples are reconstructed by querying `bandit._rewards(db, scope, t_split)` **as of $t_{\text{split}}$**—so an outcome or undo that occurred after $t_{\text{split}}$ on a pre-$t_{\text{split}}$ impression cannot leak across the validation boundary [[25]](#ref-25).
3. **Actor-Cluster Bootstrap Space Admission**: Using 500 actor-level cluster bootstrap resamples (`comparison.paired`, `default_rng(17)`):
   $$\hat{\Delta}^{(b)} = \frac{\sum_{u \in I^{(b)}} \sum_{i \in \mathcal{C}_u} \left(\ell^{\text{reduced}}_i - \ell^{\text{full}}_i\right)}{\sum_{u \in I^{(b)}} |\mathcal{C}_u|}$$
   up to 8 non-dense spaces are tested via leave-one-space-out refits; space $s$ is admitted iff it appears on $\ge 10$ validation cards and $Q_{0.025}(\{\hat{\Delta}^{(b)}\}) > 0$.
4. **Multi-Control & Cohort Gates**: A candidate must beat the active incumbent with 95% actor-bootstrap lower bound $> 0$, achieve positive log-loss reduction over the calibrated dense prior, constant training base rate, and shuffled-label control, satisfy $\Delta\text{Brier} \le +0.01$, and regress neither `new` nor `returning` cohorts ($\ge 10$ cards) by $> 0.01$ log loss. A `personal` challenger must additionally beat a *freshly fitted* shared `signals` model on returning actors ($\ge 10$ prior training decisions) by 95% actor bootstrap.

### Barrier 2: 14-Day 10% Intention-to-Treat Trial & Operational Guardrails

Passing challengers enroll eligible actors for 14 days via deterministic SHA-256 hash (`SHA256([app, surface, policy_rev, version, actor])[:13] / 2^52 < 0.10`), wait one additional `objective.window_seconds` maturation horizon, and evaluate **all-channel Intention-to-Treat (ITT)** acquisitions $Y_u$ over $[t^{\text{enroll}}_u, t^{\text{enroll}}_u + W_{\text{obj}}]$ across **all assigned actors** (including non-viewers):

| Gate Category | Exact Mathematical / Operational Requirement | Literature / Engineering Rationale |
| --- | --- | --- |
| **Telemetry Integrity** | Complete `experiment_coverage` (`--all-channels-revision`) for 100% of enrolled windows; stable active VW & logistic versions | Prevents organic cannibalization from masquerading as surface lift [[29]](#ref-29) |
| **Sample Floor & SRM** | $n_C \ge 30$, $n_T \ge 30$, exact two-sided Binomial test $p_{\text{SRM}}(n_C; n_C+n_T, 0.90) \ge 0.001$ | Detects assignment/logging corruption before testing means [[29]](#ref-29) |
| **Causal Effect** | Two-sided Satterthwaite-Welch 95% $t$-CI $[\Delta - t_{0.975,\nu}\text{SE},\; \Delta + t_{0.975,\nu}\text{SE}]$ strictly $> 0$ (oriented by $\text{sign}(w_{\text{obj}})$) | Valid under unequal arm sizes ($90/10$) and heteroskedastic user counts |
| **Internal Latency** | $\text{p95}_{\text{challenger}} \le \max\!\left(38.0\text{ ms},\; 1.25 \times \text{p95}_{\text{incumbent}} + 1.0\text{ ms}\right)$ | Accommodates $3$-space MaxSim expansion from `~2–20 ms` dense baseline while bounding tail regressions |
| **Fill & Negative Rate** | $\overline{\text{fill}}_T \ge \overline{\text{fill}}_C - 0.01$ and $\text{NegActorRate}_T \le \text{NegActorRate}_C + 0.01$ | Guards against maximizing clicks via clickbait or empty/shortened slates |

### 7.3 Incremental `Base + Delta` Stores, Lock-Free Optimistic Concurrency & Horizontal Fleet Sharding

To support live catalog mutations, multi-core concurrency, and horizontal fleet scale without distributed lock services:

1. **Rollback-Safe Two-Tier `Base + Delta` Catalogs, Graph Overlays & Display Inventories**:
   Every document write, withdrawal tombstone, or standalone `POST /v1/edges` batch appends to 4,096-generation SQLite ring buffers (`catalog_changes` and `graph_changes`, trimmed every 256 generations alongside automatic 30-day sweeps of `deleted_at` standalone edge tombstones) inside the same ACID transaction. On subsequent reads, `Engine.catalog` masks superseded rows in a boolean bitmap $\text{alive}_t \in \{0, 1\}^{|\mathcal{B}|}$, merges live vector edits into a bounded sorted delta segment $\Delta_t$ ($|\Delta_t| \le \max(512, \lfloor 0.02|\mathcal{B}|\rfloor)$), and overlays changed graph pairs via `CompositeGraphIndex` ($\le \max(2048, \lfloor 0.05|\mathcal{E}_{\mathcal{B}}|\rfloor)$ edge edits before streaming `1.0×` Base compaction), cutting single-document and 10-edge update refresh stalls at `100k–250k` items from `1.22–5.82 s` to **`0.2–0.4 ms`** while connection-scoped `TEMP` markers isolate uncommitted `SAVEPOINT` reads. Similarly, actors hiding up to $10\%$ of `public` items persist **`~101 B` delta records** (`{"base", "drop", "patch"}`) in `feed_inventories` (`DeltaGroupMap`) rather than megabyte-scale full snapshots.
2. **Optimistic Two-Phase WAL Snapshot Concurrency (`recommend_concurrent`)**:
   HTTP `/v1/recommend` workers read consistent state under a non-blocking SQLite `WAL` snapshot (`BEGIN`), close the read transaction immediately, and execute clustering, tiled BLAS/`SphericalIVF` scoring, and thread-local Vowpal Wabbit inference (`_get_thread_workspace`) concurrently across CPU cores (returning 24-hour idempotent replays directly without opening a write transaction). Commit acquires `BEGIN IMMEDIATE` for **`< 0.5 ms`**, checking a single-statement indexed watermark tuple (request ID unclaimed, catalog and per-app erasure generations, max policy revision, actor profile revision, effective actor event count including `$visible`, `first_feed` flag, cross-actor surface popularity `MAX(rowid)` high-water mark plus the owning tail app's erasure generation, surviving base/delta inventories, active VW/logistic versions, and running trial state) and recomputing once under the writer lock on any mid-flight mutation—achieving **strict serializability** at `~10×` single-node throughput.
3. **Zero-Trace Actor Erasure & Causal/Model Consistency (`DELETE /v1/profiles`)**:
   Erasing an actor $u$ executes 9 indexed B-tree deletions inside one `BEGIN IMMEDIATE` transaction (`impressions` via `decisions_actor → imp_request` without adding per-slot secondary indexes on high-volume recommendation writes, `decisions`, `events`, `states`, `evidence`, `occurrences`, `profiles`, and 5-column covering primary-key projections from `adaptive_trials` and `vw_versions` into `adaptive_actors` and `personal_readers`), leaving zero actor tombstones on disk while incrementing an anonymous per-app counter `erasures(app, generation)`. Advancing `erasures.generation` simultaneously (i) invalidates in-flight `recommend_concurrent` draws and cross-tenant SQLite `events` `rowid`-reuse windows on `popular` controls, and (ii) aborts stale off-path `adaptive.step` VW fits or trial assessments whose read snapshot predated the erasure. Co-deleting `adaptive_actors`, `decisions`, and `events` preserves `trial.assess`'s `seen == assignments.keys()` Intention-to-Treat invariant (while SRM $p \ge 0.001$ guards against differential attrition), and checking `vw_versions` diagnostics keeps `personal` canary trials closed to cold-start users even if every row in `personal_readers` is erased.
4. **Shared-Nothing Multi-Node Horizontal Sharding**:
   Because all 29 SQLite tables (`27` core tables and `2` visit-scorer tables) are strictly keyed by `app` namespace with zero cross-app state, multi-tenant platforms or cohort-partitioned deployments shard `app` namespaces horizontally across $M$ independent `tiny-rec serve` nodes behind a stateless L7 HTTP router. Catalog capacity ($M \times 10^6$ items), memory, and SQLite single-writer commit throughput scale linearly ($O(M)$) with zero inter-node coordination, while live shards migrate online via `sqlite3 .backup`.

---

## 8. Evaluation Metric Taxonomy & Epistemic Hierarchy

[`evals/metrics.py`](../evals/metrics.py) and [`evals/causal.py`](../evals/causal.py) implement a strict epistemic separation across four measurement tiers (returning `null` rather than zero whenever preconditions such as positive judgments or `history_complete` are absent):

1. **Graded & Valence-Aware Ranking Quality**:
   - *Standard $\text{NDCG}@K$*: Exponential gain $(2^{g_i} - 1)/\log_2(i + 2)$ for exhaustive grades $g \in [0, 30]$.
   - *Valence-Aware $\text{SignedNDCG}@K$* [[5]](#ref-5): For signed grades $g \in [-30, 30]$,
     $$\text{SignedNDCG}@K = \frac{\sum_{i=0}^{K-1} \text{sign}(g_{d_i})\frac{2^{|g_{d_i}|}-1}{\log_2(i+2)}}{\sum_{i=0}^{\min(K, |G^+|)-1} \frac{2^{g^+_{(i)}}-1}{\log_2(i+2)}} \in (-\infty, 1]$$
     exposing negative-item leakage invisible to unsigned metrics that clip dislikes to grade `0`.
   - *Redundancy-Aware $\text{ClusterNDCG}@K$*: Credits only the first occurrence of each semantic cluster $c(d_i)$ against ideal per-cluster maxima $g^*_C = \max_{d \in C} g_d$.
2. **Whole-Slate Diversity, Concentration & Scalable Inter-User Overlap**:
   - Intra-List Distance $\text{ILD} = 1 - \frac{1}{|\mathcal{P}_{\text{comp}}|} \sum_{(i,j) \in \mathcal{P}_{\text{comp}}} \cos(\mathbf{c}_i, \mathbf{c}_j)$, attainable cluster coverage $\frac{|\{c_1,\dots,c_n\}|}{\min(K, C_{\text{elig}})}$, avoidable repeat rate, active interest coverage, catalog exposure Gini $\frac{\sum_{i=1}^n (2i - n - 1) v_{(i)}}{n \sum_i v_{(i)}}$, Shannon catalog entropy, pre-period 80/20 Pareto long-tail share, and exact $O(|\mathcal{D}|)$ pairwise inter-user visible overlap:
     $$\text{InterUserOverlap}(\{F_u\}_{u=1}^U) = \frac{\sum_{d} \binom{c_d}{2}}{(U - 1)\sum_d c_d - \sum_d \binom{c_d}{2}}, \quad c_d = \sum_{u=1}^U \mathbb{I}[d \in F_u]$$
3. **Preference-Shift Adaptation & Verified Serendipity**:
   - Given an annotated preference shift at interaction $h_0$ partitioning relevant items into $(\mathcal{R}_{\text{new}}, \mathcal{R}_{\text{stale}}, \mathcal{R}_{\text{retained}})$, [`evals/cohorts.py`](../evals/cohorts.py) tracks interactions-to-first-new-hit and post-shift recall trajectories.
   - *Verified Serendipity*: Operationalized on fully observed, `history_complete: true` slates with known positive interests as the fraction of requested slots achieving a retained positive objective on a **verified first-seen, previously uninteracted, model-unexpected** ($\text{sim}(d, \mathcal{I}_u) < \theta_{\text{int}}$) card—explicitly noting that behavioral proxy serendipity does not directly observe subjective user surprise [[28]](#ref-28).
4. **Counterfactual Slate Diagnostics & Randomized Lift**:
   - Ordered-slate IPS, SNIPS, Doubly Robust, and Effective Sample Size $\text{ESS} = \left(\sum_n (w_n / \sum_m w_m)^2\right)^{-1}$ (tagged `"diagnostic_only"`), paired with two-sided ITT Welch $t$-intervals and 80%-power $\text{MDE}_{80} = (t_{0.975, \nu} + \Phi^{-1}(0.80))\text{SE}$.

---

## 9. Empirical Evaluation, Staged Ablations & Negative Results

All experiments below are reproducible from a clean Python 3.11 checkout via `python -m evals` and `pytest` without external services or GPUs. Hyperparameters ($\tau = 0.06$, cone quantile $0.30$ capped at $0.78$, plausible margin $0.25$, `PERSONAL_SCALE = 0.22`, total-step $\lambda_2 = 0.02 / \max(100, N \cdot E)$) were selected strictly on validation splits; reserved `--split test` evaluations were executed single-touch after freezing parameters.

### 9.1 Staged Multi-Interest & Signed-Feedback Ablation (`evals/adaptive`)

Evaluated on 32 documents encoded with `granite-embedding-97m-multilingual-r2` (`384`-d dense), `TfidfVectorizer` (`sparse`), and 3-word Granite phrase matrices (`multivector` MaxSim) across 24 validation and 24 reserved test cases (`semantic` paraphrases, `multi` `[+1.0, +0.8, -1.0]` signed triples, and `exact` SKU/entity identifiers; 30 matched random seeds per case):

| Split & Slice | Metric | Baseline (`E0`) | `+Track 1` (Aniso/Pool) | `+Track 2` (Masks/MMR) | Full `1.0.0` Stack | Net Gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Validation** (`overall`, $n=24$) | Greedy `default` $\text{NDCG}@5$ | `0.9029` | `0.9792` | `0.9792` | **`0.9792`** | **`+0.0763`** |
| **Validation** (`overall`, $n=24$) | Sampled `feed_default` $\text{NDCG}@5$ | `0.9447` | `0.9635` | `0.9658` | **`0.9658`** | **`+0.0211`** |
| **Validation** (`multi`: 2 pos, 1 neg) | Greedy `default` $\text{NDCG}@5$ | `0.7087` | `0.9377` | `0.9377` | **`0.9377`** | **`+0.2290`** |
| **Validation** (`multi`: 2 pos, 1 neg) | Sampled `feed_default` $\text{NDCG}@5$ | `0.8691` | `0.9293` | `0.9320` | **`0.9320`** | **`+0.0629`** |
| **Held-Out Test** (`overall`, $n=24$) | Greedy `default` $\text{NDCG}@5$ | `0.8584` | — | — | **`0.9655`** | **`+0.1071`** |
| **Held-Out Test** (`overall`, $n=24$) | Sampled `feed_default` $\text{NDCG}@5$ | `0.9392` | — | — | **`0.9657`** | **`+0.0265`** |
| **Held-Out Test** (`multi`: 2 pos, 1 neg) | Greedy `default` $\text{NDCG}@5$ | `0.5751` | — | — | **`0.8964`** | **`+0.3213`** |
| **Held-Out Test** (`multi`: 2 pos, 1 neg) | Sampled `feed_default` $\text{NDCG}@5$ | `0.8634` | — | — | **`0.9359`** | **`+0.0725`** |
| **Held-Out Test** (`multi` vs `equal`) | 95% Case Bootstrap CI (`default - equal`) | `[-0.369, +0.103]` | — | — | **`[+0.1142, +0.3828]`** | Strictly $> 0$ |
| **Held-Out Test** (`semantic` / `exact`) | Sampled `feed_default` $\text{NDCG}@5$ | `0.9862 / 0.9681` | — | — | **`0.9892 / 0.9719`** | `+0.0030 / +0.0038` |
| **Both Splits** (`parity` / `min_fill`) | Exact `default == dense` / Fill | `24/24` / `1.00` | `24/24` / `1.00` | `24/24` / `1.00` | **`24/24` / `1.00`** | Invariant |

### 9.2 Relevance vs. Diversity Tradeoff (`evals/cases`)

On the 16-document, 8-profile cold-start Granite suite containing deliberate near-duplicate topic pairs (`tomatoes`/`pots`, `camera`/`portrait`, `sql`/`indexes`):

| Selector Strategy | Raw $\text{NDCG}@5$ | $\text{ClusterNDCG}@5$ | $\text{Hit}@5$ | Cluster Coverage | Near-Dup Slates ($\ge 0.9$) | Mean ILD | Gain vs. Empty | Gain vs. Shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`full` (Tiny Rec Default)** | **`0.8803`** | **`0.9908`** | **`1.000`** | **`1.000`** | **`0.0%`** | **`0.2509`** | **`+0.6995`** | **`+0.6712`** |
| `content` (Greedy Cosine) | `0.9925` | `0.9656` | `1.000` | `0.825` | `87.5%` | `0.2120` | `+0.8117` | `+0.7834` |
| `unconstrained` (No Cluster Mask) | `0.9497` | `0.9263` | `1.000` | `0.850` | `75.0%` | `0.2312` | `+0.7690` | `+0.7407` |
| `tfidf` (Lexical Baseline) | `0.9242` | `0.9058` | `1.000` | `0.875` | `62.5%` | `0.2565` | `+0.7435` | `+0.7151` |
| `random` (Uniform Eligible) | `0.2253` | `0.2710` | `0.875` | `0.950` | `25.0%` | `0.2723` | `+0.0446` | `+0.0163` |
| `shuffled` (Wrong User Profile) | `0.2091` | `0.2253` | `0.625` | `1.000` | `0.0%` | `0.2560` | `+0.0283` | `0.0000` |
| `nonpersonalized` (Empty Profile) | `0.1807` | `0.2183` | `0.750` | `1.000` | `0.0%` | `0.2776` | `0.0000` | `-0.0283` |

Greedy cosine maximizes raw $\text{NDCG}@5$ (`0.9925`) by packing near-duplicate twins onto **`87.5%`** of slates. Enforcing round-robin cluster masks, plausible-rival exploration, and MMR discovery eliminates near-duplicate slates completely (**`0.0%`**) and achieves the highest redundancy-deduplicated **`0.9908` $\text{ClusterNDCG}@5$** (`100%` cluster coverage, `0` losses across all 8 profiles vs. pre-`1.0` baseline).

### 9.3 Two-Stage Hybrid Cascade Recall & CCB Reranking (`evals/hybrid`)

Across 208 documents (16 core + 192 distractors) and 8 held-out queries spanning 3 spaces (`dense` + `terms` + `phrases` MaxSim):
- **Two-Stage Cascade Fidelity**: `cascade` shortlisting (`mean rerank_pool = 108.5 / 208`) retained **40 of 40 (`100.0%` `candidate_recall`)** exhaustive top-5 items and matched `exact` 3-space $\text{NDCG}@5$ identically (**`0.9789`**, up from `0.9674` before cone calibration), outperforming Reciprocal Rank Fusion (`0.9686`), `dense_sparse` (`0.9749`), `phrases` (`0.9719`), and `terms` (`0.9604`).
- **CCB Bandit Variance Reduction**: Eliminating $400\times$ far-tail importance weights via `_plausible_mask` + multi-pass L2 CCB lifted `fixture_vw` $\text{NDCG}@5$ from **`0.8320` to `0.9015` (`+0.0695`)** with zero query losses (`"Setting camera aperture for a portrait"` jumped `0.4130 → 0.8379`; `"Long exposures for night sky photographs"` rose `0.5788 → 0.7098`).

### 9.4 Multi-Hop Relational Graph Retrieval & Bridge Provenance (`evals/graph`)

Evaluated on [`evals/graph.py`](../evals/graph.py) (`319` published documents, `131` unpublished latent hubs, `32`-d topic vectors where dense similarity deliberately favors topically adjacent distractors on cross-entity queries, `5` isolated development queries for VW `signals` training, and **40 held-out queries × 20 matched random draws** across five structural regimes):

| Method / Held-Out Task Slice | Greedy $\text{NDCG}@5$ | $\text{Recall}@5$ | Sampled `feed_ndcg` (`20` draws) | Diagnostic / Safety Invariant |
| --- | ---: | ---: | ---: | --- |
| **`hybrid_graph` (`1` Dense : `4` Graph `ACL-RPPR`)** | **`1.0000`** | **`1.0000`** | **`0.9329`** | **`100.0%` (`1.000`)** `via_document_id` bridge accuracy |
| **`vw_signals` (Learned `serializer=2` Predictor)** | **`1.0000`** | **`1.0000`** | **`0.9748`** | Held-out `log_loss = 0.0254` (vs. `0.4181` shuffled) |
| `graph_only` (`ACL-RPPR` without Dense) | `1.0000` | `1.0000` | `0.9743` | `+0.9322` $\text{NDCG}@5$ over `one_hop` |
| `one_hop` (Direct Adjacency Control) | `0.0678` | `0.0400` | `0.0678` | Fails 2-to-4-hop latent bridges & tag discovery |
| `dense_only` (32-d Vector Cosine Control) | `0.0256` | `0.0200` | `0.0349` | Ranks same-genre distractors over cast/hierarchy targets |
| `random` / `shuffled` (Negative Controls) | `0.1183 / 0.0000` | `0.1050 / 0.0000` | `0.0978 / 0.0179` | VW beats best control by **`+0.8817` $\text{NDCG}@5$** |
| *Slice 1*: `cast_bridge` (2-hop unpublished `actor:*`) | `1.0000` | `1.0000` | `0.9011` | Cross-genre films bridged via shared cast |
| *Slice 2*: `emergent_tags` (10 movie seeds → `tag:*` docs) | `1.0000` | `1.0000` | `0.9011` | `+1.0000` over `one_hop` (`eligibility.tags` cross-type) |
| *Slice 3*: `deep_hierarchy` (`Track → Album → Artist → Album → Track`) | `1.0000` | `1.0000` | `0.9011` | **`0.0%`** leakage across 300-track compilation super-hub |
| *Slice 4*: `social_antispam` (`reverse_weight = 0` endorsements) | `1.0000` | `1.0000` | `0.9884` | **`0.0%`** inbound spam exposure or reach (`spam_rate = 0`) |
| *Slice 5*: `signed_collateral` (`+Genre` + `-Actor` dislike) | `1.0000` | `1.0000` | `0.9727` | **`100.0%`** disliked-actor repulsion without genre wipeout |

### 9.5 Chronological MovieLens Signal Learning (`evals/ratings`)

Evaluated on **MovieLens Latest Small** (`100,836` timestamped ratings, `610` users, `9,742` films, global 60th/80th percentile timestamp cuts `1258420912` and `1458635171`, same-timestamp batches scored strictly before history updates, binary target $\text{rating} \ge 4.0$, $\le 20$ latest training ratings/user across `genre`, `decade`, and Beta(2,2) `community` spaces):

| Split & Predictor | Log Loss ($\downarrow$) | Brier ($\downarrow$) | PR-AUC ($\uparrow$) | ECE ($\downarrow$) | Paired $\Delta\ell$ vs. `signals` (95% Actor Bootstrap CI) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Validation** (`7,611` train / `20,166` test) — `signals` (`1.0.0`) | **`0.5895`** | **`0.2020`** | **`0.7360`** | **`0.0303`** | Reference (`0.5975` in 1-pass `v1`; `120/166` actors beat `prior`) |
| **Validation** — Calibrated `prior` | `0.6103` | `0.2111` | `0.7115` | `0.0393` | `+0.0208` (`[+0.0142, +0.0270]`) |
| **Validation** — `personal` VW (`\|u`, $\gamma=0.22$) | `0.6138` | `0.2118` | `0.7101` | `0.0428` | `+0.0243` (`[+0.0107, +0.0400]`, improved from `0.6221` in `v1`) |
| **Validation** — `rate` / `shuffled` controls | `0.6938 / 0.6923` | `0.2503 / 0.2496` | `0.5027 / 0.5276` | `0.0186` | `+0.1044` (`[+0.0828, +0.1302]`) |
| **Final Test** (`10,435` train / `20,162` test) — `signals` (`1.0.0`) | **`0.5657`** | **`0.1920`** | **`0.7437`** | **`0.0660`** | Reference (**reverses `v1` `0.5806` loss**; `74/116` actors beat `prior`) |
| **Final Test** — Calibrated `prior` | `0.5721` | `0.1948` | `0.7338` | `0.0705` | `+0.0064` (`[-0.0052, +0.0177]` across `116` mostly cold actors) |
| **Final Test** — `personal` VW (`\|u`, $\gamma=0.22$) | `0.5925` | `0.2028` | `0.7184` | `0.0724` | `+0.0268` (`[+0.0086, +0.0463]`, improved from `0.6029` in `v1`) |
| **Final Test** — `rate` / `shuffled` controls | `0.7061 / 0.7042` | `0.2564 / 0.2555` | `0.4624 / 0.4831` | `0.0886` | `+0.1404` (`[+0.0887, +0.1964]`) |

Leave-one-space-out refits on the final test split confirm statistically significant signal contribution from `genre` ($\Delta\ell = +0.0119$, 95% CI `[+0.0041, +0.0199]`) and `community` ($\Delta\ell = +0.0089$, 95% CI `[+0.0006, +0.0187]`), while `decade` is redundant/noisy ($\Delta\ell = -0.0072$, 95% CI `[-0.0153, +0.0001]`)—directly validating `validation.py`'s requirement that an extra space show a positive bootstrap lower bound before admission. Furthermore, because `18,241 / 20,162` (`90.5%`) of chronological final-test ratings come from cold-start actors unseen in the earlier 80% timeline, `personal` trails shared `signals` even with hierarchical shrinkage—confirming the necessity of gating `personal` models on returning-reader validation cohorts (`>= 10` prior decisions) and falling back to `shared_version` for new users.

### 9.6 Position Debiasing, Responsiveness & Wrong-Prior Bandit Recovery

1. **Linear-PAL Position-Bias Sub-Ablation**: Under steep 4-slot examination decay $\mathbf{e} = [0.92, 0.48, 0.25, 0.12]$ across 10 training-order shuffles where a superior item (`p_true = 0.85`) is buried at Slot 3 90% of the time behind a mediocre Slot-0 leader (`p_true = 0.35`):
   - *1-Pass `serializer=1`*: Slot-0 Brier = `0.13580`, pairwise accuracy = `0.333`, shuffle prediction std = `0.02769`.
   - *Multi-Pass `serializer=2` without `|b` PAL*: Slot-0 Brier = `0.14432` (severe examination underestimation on deep items).
   - *Full `serializer=2` + Linear-PAL `|b`*: Slot-0 Brier = **`0.07746` (`-43.0%` error)**, `exact_top1 = True` (deep gem consistently promoted above Slot-0 decoy), shuffle std = **`0.02312` (`-16.5%`)**.
2. **Immediate Single-Save & Undo Responsiveness**: Across 101 controlled HTTP replays of `examples/first_feed.py`, saving one non-onboarding article shifted next-request topic match from **`28/101` to `101/101`**, and sending `value: false, state_revision: 2` restored the exact original recommendation **`101/101` times**.
3. **Wrong-Prior Bandit Learnability Probe**: On a 2-action bandit with an inverted prior where only the lower-prior item produces reward `1.0`, deterministic serving ($\epsilon = 0$) failed `20/20` trials (`0%` recovery), $\epsilon = 0.05$ converged within 80 decisions in `18/20` trials, and Tiny Rec's **$\epsilon = 0.15$ converged in `20/20` trials** (selecting the true winner in `1,833 / 2,000` subsequent draws).

### 9.7 Systems Footprint, Latency & `100k–1M` Scaling (Dense, Hybrid & Graph-IVF)

Measured in-process on Apple Silicon (`macOS arm64`, Python 3.11, SQLite WAL) via `evals/bench.py` and paired interleaved harnesses:

| Workload & Mode | Internal / HTTP p50 | Internal / HTTP p95 | Throughput (1 Worker) | Memory / Storage Footprint |
| --- | ---: | ---: | ---: | --- |
| **1,000 Docs (384-d Dense)** — Warm Unseeded *(engine internal)* | `~0.75 ms` | **`0.888 ms`** | `>1,000 req/s` | `-1.42%` vs. pre-`1.0` baseline |
| **1,000 Docs (384-d Dense)** — Warm Seeded *(engine internal)* | `~1.25 ms` | **`1.503 ms`** | `~660 req/s` | `-1.16%` vs. pre-`1.0` baseline |
| **1,000 Docs (384-d Dense)** — Returning Reader ($H=120 \to \le 16$ medoids) | `~3.90 ms` | **`4.665 ms`** | `~215 req/s` | Bounded $O(N \cdot 16 \cdot D)$ (`+0.16%`) |
| **1,000 Docs Mixed 3-Space** (`384-d + 20 sparse + 4×32 MaxSim`) — `dense` / `shadow` | `2.10 / 2.26 ms` | **`2.21 / 2.38 ms`** | — | Post-draw shadow cost `+0.17 ms` |
| **1,000 Docs Mixed 3-Space** — `learned` (`signals` reranking ~92 merged items) | `4.49 ms` | **`4.69 ms`** | — | Well inside **`38.0 ms`** p95 budget |
| **1,000 Docs Mixed 3-Space** — Full Fixed `hybrid` Cascade | `10.18 ms` | **`11.08 ms`** | — | `cascade` beats `exact` (`14.75 vs 19.09 ms`) |
| **10,000 Docs (384-d Dense, Full HTTP + SQLite WAL Commit)** — Warm `recommend` | **`2.43–2.83 ms`** | **`3.32 ms`** (`p99: 3.39 ms`) | **`345.0 req/s`** | **`2,121–2,159 B/doc`**, `85.6 MB` RSS (`0.4 ms` write refresh) |
| **10,000 Docs (Full HTTP + SQLite WAL Commit)** — Returning `recommend` | **`4.26 ms`** | **`4.92 ms`** | **`228.3 req/s`** | `17.86 KB/new decision`, `101 B` hide-delta |
| **10,000 Docs (Full HTTP + SQLite WAL Commit)** — `POST /v1/events` / Indexing | `1.06 / 2.24 ms` | **`1.34 / 2.56 ms`** | **`902.6 / 439.6 ops/s`** | `491.5 B/event`; wheel **`114 KB`** |

- **Cache & Binary Codec Ablation (`3,000` & `10,000` Docs)**: Replacing raw text + JSON vectors with host-supplied binary `<f4` blobs shrank 10,000-doc SQLite footprint by **67% (`114.9 MB → 37.7 MB`, `-78%` per document)**. Disabling in-memory caches separately on 3,000 documents raised median engine time from **`1.39 ms`** (both caches) to **`2.00 ms`** (no cluster group cache) and **`19.51 ms`** (`14×` slower without the generation-keyed `Catalog` cache), with 100% identical returned document IDs.

#### Columnar `float16 + inv_norm`, Incremental Delta & `100k–1M` Scaling Ablation

Comparing the pre-columnar Python-dict/full-reload engine against the columnar `float16 + inv_norm` + `Base/Delta` + optimistic-WAL + `SphericalIVF` stack on identical workloads (`macOS arm64`, Python 3.11, 384-d dense & 3-space hybrid):

| Scale & Workload | Pre-Columnar Baseline | Current Columnar + IVF Engine | Measured Gain |
| --- | ---: | ---: | --- |
| **`100,000` Docs (384-d)** — Steady / Reload-Peak Traced Heap | `288.8 MiB` / `~741 MiB` | **`89.4 MiB` / `93.4 MiB`** (`175.8 MB` RSS) | **`-69.0%` steady / `-87.4%` peak heap** (`0.96 KB/doc`) |
| **`100,000` Docs (384-d, 100% Exact)** — Warm 1-Ref / 16-Ref Returning p50 | `69.30 ms` / `100.48 ms` | **`7.79 ms` / `18.19 ms`** (`131.2 req/s`) | **`8.9×` / `5.5×` faster** (inside `38 ms` trial budget) |
| **`100,000` Docs (384-d)** — 1-Hidden-Item First Request & Inventory Write | `409.16 ms` (`504 KB` blob) | **`12.53 ms` (`101 B` delta)** | **`32.7×` faster · `5,115×` smaller SQLite write** |
| **`100,000` / `250,000` Docs** — 1-Doc `PUT`/`DELETE` Refresh Stall | `1,220.2 ms` / `5,818.6 ms` | **`0.2 ms` / `0.3 ms`** | **`6,100×` / `19,395×` faster** (`Base + Delta`) |
| **`25,000` Docs 3-Space Hybrid** (`384-d + 25 sparse + 8×64 MaxSim`) | `342.8 MiB` heap · `43.51 ms` p50 | **`63.5 MiB` heap · `15.22 ms` p50** | **`-81.5%` RAM (`5.4×` smaller) · `2.9×` faster** |
| **`20,000` Untagged Docs** — Inferred `spaces-cosine-v2` Leader Clustering | `3,710.9 ms` (`SGEMV`) | **`231.8 ms`** (`B=512` `SGEMM` + ULP replay) | **`16.0×` faster** (`100%` identical cluster IDs) |

#### Large Dense Catalogs (`250,000` to `1,000,000` Items via `SphericalIVF`)

The [clustered topic fixture](../tests/test_ivf_resources.py) evaluates 384-dimensional vectors across 120 host topic labels in 12 broad subjects under the default `float16` + `SphericalIVF` (`ivf_min_docs = 150,000`, `< 1.5%` index RAM overhead) configuration, including full recommendation selection and SQLite commit:

| Documents | Profile | Rows Scored by `cascade` | Warm Draws | Engine p50 | Catalog Heap (`tracemalloc`) |
| ---: | --- | ---: | ---: | ---: | ---: |
| **250,000** | 6 saves, 10 seeds & 1 hidden item (`16` refs) | `82,769` (`33.1%`) | `11` | **`22.02 ms`** | **`223.04 MiB`** (`345.4 MB` RSS) |
| **1,000,000** | 1 seed | `128,413` (`12.8%`) | `15` | **`20.16 ms`** | **`891.06 MiB`** |
| **1,000,000** | 3 seeds in distinct subjects | `293,138` (`29.3%`) | `15` | **`43.38 ms`** | **`891.06 MiB`** |

With seeds at rows `0` or `0, 10, 20` on the clustered 120-topic catalog, the first three requests of each million-row run recovered **64 of 64 (`100%`)** exhaustive candidates. Embedding geometry governs IVF efficiency: on a separate unclustered 250,000-row catalog of i.i.d. isotropic Gaussian noise (`cos ~ N(0, 1/384)` with zero cluster structure), `cascade` ran at **`7.71 ms` p50** (1-ref) and **`33.98 ms` p50** (16-ref) while recovering `20`, `21`, and `50` of `64` exhaustive noise neighbors for `1`, `3`, and `16` random seeds respectively. Operators requiring guaranteed `100%` recall on weakly clustered spaces should set [`retrieval_mode: "exact"`](operations.md#large-dense-catalogs).

#### Power-Law Graph CSR, Bounded-Edge Scratch & `250k–1M` `SphericalIVF ∪ Graph` Cascade

Evaluated across [`tests/test_graph_scale_and_parity.py`](../tests/test_graph_scale_and_parity.py) (`100,000` documents, `1,199,954` power-law directed edges with max degree $\ge 20{,}000$, adversarial star topologies) and [`evals/bench.py`](../evals/bench.py) (`--fast-load --edges-per-doc`, 384-d `float16` dense + ring/hub entity graph, `ivf_min_docs = 150,000`, full HTTP + SQLite WAL commit):

| Graph / Hybrid Workload | Key Resource or Latency Metric | Verified Measurement |
| --- | --- | --- |
| **`100,000` Docs + `1.20M` Power-Law Edges** (`max_deg >= 20k`) | `GraphIndex` CSR heap / 16-ref (`12 pos + 4 neg`) walk p50 / 10-edge delta refresh | **`8.02 MiB` heap** (`~84 B/doc`) · **`0.645 ms` walk** · **`0.406 ms` refresh** |
| **`100,000` Docs Sparse `Signal.members` Readout** | Peak traced per-request graph readout (`Base` / `CompositeGraphIndex` overlay) | **`102.9 KiB` / `103.8 KiB`** (`100%` identical priors, zeros & `via` vs. dense array) |
| **Adversarial Star Scratch Cap** (`MAX_WALK_EDGES = 16,384`) | `6,000`-leaf unit-weight star / `100,000`-leaf `0.001`-weight star walk peak | **`401.2 KiB`** / **`4.18 KiB`** (down from **`6.49 MiB`** unbudgeted; `-99.94%`) |
| **`250,000` Docs + `2.0M` Edges (`IVF ∪ Graph`, 4 Workers)** | Dense rows scored / Concurrent `4`-worker warm p50 (`p95`) / Post-10-edge 1-req | **`28,149` (`11.3%`)** · **`41.7 ms` p50** (`51.5 ms` p95) · **`13.0 ms` after update** |
| **`1,000,000` Docs + `6.0M` Edges (`IVF ∪ Graph`, 1 Worker)** | Dense rows scored / Warm HTTP+WAL p50 (`p95`) / Post-10-edge 1-req | **`110,616` (`11.1%`)** · **`22.54 ms` p50 (`27.19 ms` p95, `43.1 req/s`)** · **`31.4 ms`** |
| **`1,000,000` Docs + `6.0M` Edges (`IVF ∪ Graph`, 4 Workers)** | Single-process 4-thread queued p50 (`p95`) & aggregate throughput | **`92.6 ms` p50** (`110.7 ms` p95, `41.8 req/s`; motivates 1 shard/process per core group) |
| **Exact Dense Backfill Parity (`4k` & `250k` Hybrid Fixtures)** | Max difference vs. exhaustive cosine, dislike penalty & fused score on `Graph \ IVF` | **`<= 2e-6`** (`SphericalIVF` retains its `4,096`-row cone sketch) |

### 9.8 Negative Results, Null Findings & Rejected Mechanisms

Transparent reporting of what *failed*, showed null effect, or was rejected is essential to a trustworthy baseline [[26]](#ref-26):

1. **Rejected: 180-Round Synthetic Startup VW Pretraining**: An early `0.1` prototype trained VW on synthetic content-score rewards at server startup. Across 400 unique-score probes (widths 2, 5, 16, 64), the synthetic model picked the identical argmax as the raw content prior **400/400 times** while adding startup latency and hurting diversity-constrained `cases.json` $\text{NDCG}@5$ (`0.8163` vs. `0.8779`). Removed completely in favor of direct `version = 0` prior serving.
2. **Rejected: Unweighted Equal Hybrid Fusion as Default**: On `evals/hybrid` and `evals/adaptive`, unweighted `1:1:1` fusion (`0.8539` sampled test $\text{NDCG}@5$) substantially underperformed dense-first (`0.9657`) on natural paraphrases and multi-interest profiles because noisy TF-IDF surface overlap overrode semantic intent (`75.5%` of the hybrid gap traced to TF-IDF preferring `"lens"` over `"aperture"` by `+0.132`). Motivated `dense_first: true` with shadow-logged learned space admission.
3. **Rejected: Purely Relative Latency Guardrail (`1.25 × p95 + 1 ms`)**: An incumbent dense+shadow path running at `2.4–19.8 ms` left a purely relative limit (`4.0–25.7 ms`) too tight for legitimate 3-space MaxSim expansion (`4.7–37.6 ms` across hardware loads), motivating the hybrid floor $\max(38.0\text{ ms}, 1.25\,\text{p95}_0 + 1.0\text{ ms})$.
4. **Documented Single-Case Neighborhood Tradeoff (`evals/adaptive` Case 11)**: Across all 24 held-out test cases (`9 wins / 14 ties / 1 loss` on `feed_default`), the sole sampled-feed regression (`0.9412 → 0.8264`) occurred on Case 11 (`+white clay [1.0], +tiny bugs on blossoms [0.8], -relief prints [-1.0]`). Under the pre-`1.0` baseline, **greedy `default` scored `0.0000`** (subtracting uncentered `-relief prints` wiped out `+white clay` completely, and only lucky 15% uniform random draws surfaced pottery in sampled feeds!). In `1.0.0`, both greedy (`0.8340`, **`+0.8340`**) and sampled feeds (`0.8264`) deterministically surface relevant items, experiencing only mild craft-domain attenuation between pottery and linocut printmaking. Per strict single-touch test discipline, no parameters were tuned after inspecting test Case 11.
5. **Rejected: Uniform $K$-Hop Graph Expansion & Unbudgeted Degree-Only Push Thresholds**: Uniform BFS / un-pruned message passing across $K \ge 3$ hops flooded `evals/graph`'s 300-track compilation hub with unrelated tracks and inflated tail latency on power-law hubs, motivating degree-scaled `ACL-RPPR` ($\varepsilon\, w_{\text{out}}(u)$ + $\beta = 0.35$ in-degree discounting). During follow-up verification (`runs/graph-1228`), we further discovered that weighted-degree thresholding alone fails worst-case memory bounds under sub-unit weights: a `100,000`-leaf star with edge weight `0.001` has $w_{\text{out}} = 100$ ($\varepsilon w_{\text{out}} = 0.015 \ll 1.0$), causing a single walk to allocate **`6.49 MiB`** of neighbor buffers. Adding the pre-allocation `MAX_WALK_EDGES = 16,384` cap with cardinality-guarded priority $r(u)/\max(w_{\text{out}}(u), \text{card\_out}(u))$ reduced that exact adversarial walk to **`4.18 KiB`** without degrading any offline retrieval gate (`24/24` passing).
6. **Documented Null Result: Post-Watch Rating Classification on Sparse Tag Graphs (`evals/ratings` `with_graph`)**: On chronological MovieLens Latest Small (`100,836` ratings), augmenting the 3-space baseline (`genre`, `decade`, `community`, holding the fused `prior` anchor fixed) with a leak-free `ACL-RPPR` graph space (`genre@0.45`, `decade@0.25`, and user-applied `tag@1.0` activated strictly after each tag's timestamp) yielded **no statistically significant improvement** in binary post-watch `rating >= 4.0` classification:
   - *Validation (`20,166` rated examples)*: Log loss `0.58947 → 0.58969`, Brier `0.20195 → 0.20202`, PR-AUC `0.73598 → 0.73469`, 95% paired user-cluster bootstrap CI for log-loss reduction **`[-0.00151, +0.00122]`**.
   - *Final Test (`20,162` rated examples)*: Log loss `0.56569 → 0.56398`, Brier `0.19203 → 0.19128`, PR-AUC `0.74373 → 0.74339`, 95% paired user-cluster bootstrap CI **`[-0.00062, +0.00408]`** (both intervals span zero).
   Two structural mechanisms explain this null finding: (i) **estimand mismatch (post-watch star thresholding vs. top-$K$ candidate retrieval)**—conditioning on movies the user *already selected to watch* makes global `community` quality and direct `genre` affinity dominant, whereas multi-hop bridges primarily help *retrieve* unseen items across entity boundaries; and (ii) **extreme bridge sparsity in `ml-latest-small`**—the dataset contains zero cast/director edges, `ACL-RPPR` deliberately halts the 19 broad genre and decade super-hubs at Hop 1, and **`88%–89%` of catalog films carry zero prior user tags** (`1,081 / 9,742` movies tagged at the 60% validation cut; `1,180 / 9,742` at the 80% test cut). Crucially, because `actor_bootstrap_95[0] <= 0`, Tiny Rec's autonomous screener (§7 Barrier 1) **correctly withholds graph space promotion** on sparse/redundant graphs rather than adding zero-value complexity.

---

## 10. Limitations, Threats to Validity & Future Research Directions

1. **No Claim of Live User Lift from Offline Suites**: All gains reported in §9 measure offline ranking alignment (`cases`, `hybrid`, `graph`, `adaptive`), historical rating calibration (`MovieLens`, which is self-selected and lacks Tiny Rec display propensities), and synthetic position-bias recovery. Establishing causal lift on user retention, saves, or revenue requires executing Tiny Rec's built-in randomized `experiment` (`control: "greedy"` or `"no_feed"`) or 14-day `adaptive` canary trial on live traffic with attested all-channel coverage.
2. **Sub-Linear Multi-Interest IVF, `SphericalIVF ∪ Graph` & Cross-Shard Retrieval Boundaries ($10^6\text{--}10^9$ Items)**: Single-part dense spaces—alone or fused with arbitrary `graph` spaces via `SphericalIVF ∪ Graph` exact dense backfill—scale to $\sim 10^6$ items per shard in `< 1 GiB` RAM (`20.16–22.54 ms` single-worker warm p50), while multi-tenant and cohort-partitioned deployments scale linearly across shared-nothing L7-routed SQLite shards ([`architecture.md`](architecture.md#6-horizontal--multi-core-scaling-architecture)). Three systems trade-offs merit future work: (i) *multi-hobby union fan-out*, where probing $8\%$ of centroids independently across 16 orthogonal medoids can scan $30\%\text{--}60\%$ of lists (motivating adaptive sub-linear per-reference probe budgets $O(K / \sqrt{|\mathcal{R}^+|})$); (ii) *`SphericalIVF + Sparse` backfill*, extending `SphericalIVF ∪ Graph`'s exact dense cosine backfill to sparse lexical proposals (currently `Dense + Sparse` uses exhaustive dense scoring to preserve denominator weights and dislike penalties, while `SphericalIVF`'s `4,096`-row cone sketch can differ slightly from exhaustive quantiles on skewed embeddings); and (iii) *un-tagged cold clustering & single-process thread contention*, where omitting `metadata.cluster` incurs $O(N \cdot C \cdot D)$ blocked `SGEMM` cost at initial inventory creation, and running 4 concurrent HTTP threads inside a single 1M-row Python process queues behind internal BLAS/tile parallelism (`92.6 ms` 4-worker p50 vs. `22.5 ms` 1-worker p50, motivating multi-shard process deployment across CPU core groups). For single global catalogs of $10^7\text{--}10^9$ items, pair an upstream sharded ANN retriever with Tiny Rec's `allowlist` stateful reranking and bandit trial layer.
3. **Multi-Clock Candidate Generation Extensions**: With synchronous typed catalog and latent-bridge graph walks (`ACL-RPPR`, `< 1 ms`) now integrated directly on the live request path, Tiny Rec's transactional proposal and audit architecture points naturally toward two asynchronous enrichment tiers off the serving loop:
   - **Medium-Clock Collaborative Co-Occurrence Mining**: Offline empirical-Bayes co-engagement edge extraction (`Pixie` / `GraphJet`-style [[31]](#ref-31), [[37]](#ref-37)) materializing thresholded item-to-item affinity edges into a dedicated `graph` space when cross-user interaction density permits—subject to $k$-anonymity support floors so single-actor erasure (`DELETE /v1/profiles`) cannot leak individual history through surviving collaborative edges.
   - **Slow-Clock LLM Catalog Enrichment & Gap Exploration**: Offline schema-constrained attribute extraction and evidence-backed long-tail interest hypothesis generation (`SERAL` [[32]](#ref-32)) publishing structured `POST /v1/edges` relations and expiring candidate proposals into the same live ranker and randomized trial framework.

### Reproducing All Benchmarks

```sh
uv sync --locked --group dev --group eval --python 3.11
uv run --locked --group eval pytest -q
uv run --locked --group eval python -m evals cases    --gates evals/gates.json          --output /tmp/cases.json
uv run --locked --group eval python -m evals hybrid   --gates evals/hybrid-gates.json   --output /tmp/hybrid.json
uv run --locked --group eval python -m evals graph    --gates evals/graph-gates.json    --output /tmp/graph.json
uv run --locked --group eval python -m evals adaptive --split validation --gates evals/adaptive-gates.json --output /tmp/adaptive-val.json
uv run --locked --group eval python -m evals adaptive --split test       --gates evals/adaptive-gates.json --output /tmp/adaptive-test.json
uv run --locked --group eval python -m evals bench    --documents 10000 --requests 50 --limit 10 --output /tmp/bench-10k.json
uv run --locked --group eval python -m evals bench    --fast-load --documents 250000 --requests 20 --workers 4 --ivf-min-docs 150000 --output /tmp/bench-250k.json
uv run --locked --group eval python -m evals bench    --fast-load --documents 250000 --edges-per-doc 8 --requests 20 --workers 4 --ivf-min-docs 150000 --output /tmp/bench-250k-graph.json
```

---

## 11. References

1. <span id="ref-1">**[1]**</span> Z. Li, C. Pan, and H. Qi. *RELAY: One Query, Two Roles for Sequential Recommendation*. arXiv:2610.36000, 2026. https://arxiv.org/abs/2610.36000
2. <span id="ref-2">**[2]**</span> Z. Shangguan et al. (LinkedIn). *PAIR: Preference-Aligned Intent Retrieval for Premium People Recommendation at LinkedIn*. arXiv:2610.30941, 2026. https://arxiv.org/abs/2610.30941
3. <span id="ref-3">**[3]**</span> X. Wang, C. Yu, and R. Ming. *Residual Calibration via Local Feature-Space Refinement (LAPE)*. In *NeurIPS*, arXiv:2610.30652, 2026. https://arxiv.org/abs/2610.30652
4. <span id="ref-4">**[4]**</span> G. Brouillette et al. *Finding the Right Balance: Relevance and Diversity in LLM Retrieval*. arXiv:2610.09412, 2026. https://arxiv.org/abs/2610.09412
5. <span id="ref-5">**[5]**</span> M. Kim, J. Hwang, and H. Park. *What Gets Measured Gets Managed: Sign-aware Recommendation Needs Sign-aware Evaluation*. arXiv:2609.33346, 2026. https://arxiv.org/abs/2609.33346
6. <span id="ref-6">**[6]**</span> Y. Fu et al. (Baidu). *MuSeR: Scalable Long-sequence Recommendation with Multi-interest Modeling*. arXiv:2609.23677, 2026. https://arxiv.org/abs/2609.23677
7. <span id="ref-7">**[7]**</span> Mao et al. (Alibaba). *MIMA: Multi-Interest Recommendation via Multi-Positive Exclusive Assignment*. arXiv:2609.12842, 2026. https://arxiv.org/abs/2609.12842
8. <span id="ref-8">**[8]**</span> Liu et al. (Snap Inc.). *SetMIR: Multi-Interest Retrieval as Set Prediction*. arXiv:2608.30251, 2026. https://arxiv.org/abs/2608.30251
9. <span id="ref-9">**[9]**</span> H. Liu, Y. Chen, Z. Wang, and X. Tang. *Which Negatives Matter? Ask Your Text Encoder: Adaptive Similarity Margins for Dense-Caption Retrieval (HN-CLIP)*. arXiv:2608.18521, 2026. https://arxiv.org/abs/2608.18521
10. <span id="ref-10">**[10]**</span> Q. P. Nguyen, P. Albert, L. Vuong, and J. Monteil. *BACH: A Bayesian Admixture of Contrastive Heads for Multi-Interest Two-Tower Retrieval*. arXiv:2607.08107, 2026. https://arxiv.org/abs/2607.08107
11. <span id="ref-11">**[11]**</span> V. S. R. Parupudi. *Anisotropy Decides Cosine vs. Rank Metrics for Text Embeddings*. arXiv:2606.29571, 2026. https://arxiv.org/abs/2606.29571
12. <span id="ref-12">**[12]**</span> Z. Xie et al. *Quotient DAGs for Off-Policy Evaluation: Forward-Flow Importance Sampling and Exact Slate Propensities*. arXiv:2605.29500, 2026. https://arxiv.org/abs/2605.29500
13. <span id="ref-13">**[13]**</span> J. Jiang, Y. Huo, X. Zhan, C. Wang, and J. Zhang. *Breaking the Curse of Repulsion: Optimistic Distributionally Robust Policy Optimization for Off-Policy Generative Recommendation*. arXiv:2602.10430, 2026. https://arxiv.org/abs/2602.10430
14. <span id="ref-14">**[14]**</span> H. Cheng, Y. Yang, H. Tao, and F. Zhang (LinkedIn). *Isotonic Layer: A Unified Framework for Recommendation Calibration and Debiasing*. arXiv:2603.06589, 2026. https://arxiv.org/abs/2603.06589
15. <span id="ref-15">**[15]**</span> V. D. Pawar. *Linear-PAL: A Lightweight Ranker for Mitigating Shortcut Learning in Personalized, High-Bias Tabular Ranking*. arXiv:2602.00013, 2026. https://arxiv.org/abs/2602.00013
16. <span id="ref-16">**[16]**</span> Ren et al. *Mean Bias and Training-Free Mean-Centering Renormalization in Dense Text Embeddings*. arXiv:2511.11041, 2025. https://arxiv.org/abs/2511.11041
17. <span id="ref-17">**[17]**</span> Z. Fan et al. (Pinterest). *Synergizing Implicit and Explicit User Interests: A Multi-Embedding Retrieval Framework at Pinterest*. arXiv:2506.23060, 2025. https://arxiv.org/abs/2506.23060
18. <span id="ref-18">**[18]**</span> M. A. Islam, K. Vasilaky, and E. Zheleva. *A Control Function Framework for Mitigating Position Bias in Learning to Rank Systems (RESA)*. In *ACM RecSys*, arXiv:2506.06989, 2026. https://arxiv.org/abs/2506.06989
19. <span id="ref-19">**[19]**</span> A. Pal et al. (Pinterest & Stanford). *PinnerSage: Multi-Modal User Embedding Framework for Recommendations at Pinterest*. In *KDD*, arXiv:2007.03634, 2020. https://arxiv.org/abs/2007.03634
20. <span id="ref-20">**[20]**</span> H. Guo et al. (Huawei). *PAL: A Position-bias Aware Learning Framework for CTR Prediction in Live Recommender Systems*. In *ACM RecSys*, pp. 452–456, 2019. https://doi.org/10.1145/3298689.3347033
21. <span id="ref-21">**[21]**</span> K. Ethayarajh. *How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings*. In *EMNLP*, arXiv:1909.00512, 2019. https://arxiv.org/abs/1909.00512
22. <span id="ref-22">**[22]**</span> A. Swaminathan, A. Krishnamurthy, A. Agarwal, M. Dudík, J. Langford, D. Jose, and I. Zitouni. *Off-policy evaluation for slate recommendation*. In *NeurIPS*, arXiv:1605.04812, 2017. https://arxiv.org/abs/1605.04812
23. <span id="ref-23">**[23]**</span> Chang et al. (Google / YouTube). *Factorized Latent Value Models for Multi-Behavior Short-Form Video Recommendation (FLVM)*. In *ACM RecSys*, arXiv:2609.32839, 2026. https://arxiv.org/abs/2609.32839
24. <span id="ref-24">**[24]**</span> R. Zhan et al. *Deconfounding Duration Bias in Watch-time Prediction for Video Recommendation*. In *KDD*, arXiv:2206.06003, 2022. https://arxiv.org/abs/2206.06003
25. <span id="ref-25">**[25]**</span> Y. Ji, A. Sun, J. Zhang, and C. Li. *A Critical Study on Data Leakage in Recommender System Offline Evaluation*. *ACM TOIS*, arXiv:2010.11060, 2020. https://arxiv.org/abs/2010.11060
26. <span id="ref-26">**[26]**</span> *On the External Validity of Offline Recommender System Comparisons across Datasets and Targets*. arXiv:2607.25097, 2026. https://arxiv.org/abs/2607.25097
27. <span id="ref-27">**[27]**</span> *Unmasking Cold-Start Retrieval Bottlenecks in Multi-Stage Recommendation*. arXiv:2606.29947, 2026. https://arxiv.org/abs/2606.29947
28. <span id="ref-28">**[28]**</span> *Experienced Serendipity in Personalized Feeds: Qualitative and Behavioral Evidence*. arXiv:2505.15440, 2025. https://arxiv.org/abs/2505.15440
29. <span id="ref-29">**[29]**</span> A. Fabijan, J. Gupchup, S. Gupta, J. Omhover, W. Qin, L. Vermeer, and P. Dmitriev (Microsoft). *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments*. *Microsoft Research Data Quality Series*, 2021.
30. <span id="ref-30">**[30]**</span> O. Khattab and M. Zaharia. *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT*. In *SIGIR*, arXiv:2004.12832, 2020 (and *ColBERTv2*, *NAACL* 2022). https://arxiv.org/abs/2004.12832
31. <span id="ref-31">**[31]**</span> C. Eksombatchai et al. (Pinterest). *Pixie: A System for Recommending 3+ Billion Items to 200+ Million Users in Real-Time*. In *WWW*, arXiv:1711.07601, 2018. https://arxiv.org/abs/1711.07601
32. <span id="ref-32">**[32]**</span> *SERAL: Structured Evidence Retrieval and Agentic Long-Tail Recommendation*. arXiv:2502.13539, 2025. https://arxiv.org/abs/2502.13539
33. <span id="ref-33">**[33]**</span> R. Andersen, F. Chung, and K. Lang. *Local Graph Partitioning using PageRank Vectors*. In *IEEE FOCS*, pp. 475–486, 2006. https://doi.org/10.1109/FOCS.2006.44
34. <span id="ref-34">**[34]**</span> A. Bojchevski, J. Klicpera, B. Perozzi, A. Kapoor, M. Blais, B. Rózemberczki, M. Lukasik, and S. Günnemann. *Scaling Graph Neural Networks with Approximate PageRank (PPRGo)*. In *KDD*, pp. 2464–2473, arXiv:2007.01570, 2020. https://arxiv.org/abs/2007.01570
35. <span id="ref-35">**[35]**</span> B. Paudel, F. Christoffel, C. Newell, and A. Bernstein. *Updatable, Accurate, Diverse, and Scalable Recommendations for Interactive Applications ($\text{RP}^3\beta$)*. *ACM Transactions on Interactive Intelligent Systems (TiiS)*, 7(1):1–34, 2016. https://doi.org/10.1145/2955101
36. <span id="ref-36">**[36]**</span> X. He, K. Deng, X. Wang, Y. Li, Y. Zhang, and M. Wang. *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*. In *SIGIR*, pp. 639–648, arXiv:2002.02126, 2020. https://arxiv.org/abs/2002.02126
37. <span id="ref-37">**[37]**</span> A. Sharma, J. Jiang, P. Bommannavar, B. Larson, and J. Lin (Twitter). *GraphJet: Real-Time Content Recommendations at Twitter*. *PVLDB*, 9(13):1281–1292, 2016. https://doi.org/10.14778/3007263.3007267
38. <span id="ref-38">**[38]**</span> T. Derr, Y. Ma, and J. Tang. *Signed Graph Convolutional Network (SGCN)*. In *IEEE ICDM*, pp. 929–934, arXiv:1808.06354, 2018. https://arxiv.org/abs/1808.06354
