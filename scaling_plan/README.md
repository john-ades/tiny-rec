# Tiny Rec $10^5 \to 10^6+$ Scaling & Minimum-RAM Execution Plan (Codex Handoff)

This directory contains a 6-phase, self-contained engineering specification to scale **Tiny Rec (`1.0.0`)** well past $10^5$ live items per tenant (targeting $10^5 \to 2 \times 10^6+$ items) while reducing steady-state and peak RAM to the physical minimum (`float16` + `<f4` inverse-norm calibration in columnar Structure-of-Arrays form) **with zero degradation in ranking quality, propensities, causal trials, or API compatibility**.

---

## Execution Order & Phase Map

Execute the phases **strictly in order (`Phase_1.md` → `Phase_6.md`)**. Each phase builds directly on the data structures of the preceding phase and MUST leave the repository green (`pytest`, `ruff`, `ty`, and `evals` gates all passing) before moving to the next phase.

| Phase | Specification File | Core Architectural Change | Primary Files Touched | Target Impact (`100k–1M` Docs) |
| :---: | --- | --- | --- | --- |
| **1** | [`Phase_1.md`](./Phase_1.md) | Columnar SoA `CatalogSegment`, `float16 + inv_norm` dense/multivector backing arrays, CSR/CSC sparse index (fixing `frombuffer` BLOB-pinning leak & `20.8×` dict bloat), streaming `1.0×` loader, flyweight views | `vectors.py`, `retrieval.py`, `engine.py`, `api.py`, `cli.py` | **RAM `-65%` to `-82%`** (`100k` 384-d steady heap `289 → ~96 MiB`, reload peak `741 → ~105 MiB`; `100k` 3-space hybrid `1.37 GiB → ~260 MiB`) |
| **2** | [`Phase_2.md`](./Phase_2.md) | Rollback-safe `catalog_changes` log + Base/Delta `Catalog` (`base_alive` bitmask + `≤1,024`-doc delta segment + automatic background/threshold compaction) | `store.py`, `vectors.py`, `engine.py` | **1-doc `PUT`/`DELETE` stall `5.8 s → < 2 ms`** at `250k` docs (`< 3 ms` at `1M`); 100% SQLite rollback safety |
| **3** | [`Phase_3.md`](./Phase_3.md) | Zero-copy masked retrieval (`8,192`-row L2 `fp16→fp32` BLAS tiles), exact `O(N)` histogram-refined 30th-percentile cone quantile, `np.bincount` sparse scoring, `O(N)` `argpartition` `shortlist()`, `O(1)` `routing.resolve()` | `retrieval.py`, `ranking.py`, `routing.py`, `engine.py` | **`250k` warm p50 `195 → ~16 ms`**; `250k` 16-ref + 1-hide p50 `1,403 → ~32 ms`; peak scratch RAM `< 16 MiB` at `1M` docs |
| **4** | [`Phase_4.md`](./Phase_4.md) | Base + Delta `feed_inventories` (`~120 B` per-user hide delta vs `1.26 MB` full snapshot), pinned base inventory cache, streaming `prune`, blocked `SGEMM` (`B=512`) exact leader clustering | `feed.py`, `engine.py`, `maintenance.py`, `evals/ledger.py` | **1-hide SQLite write `1.26 MB → ~120 B`**; untagged `20k` inferred clustering `3.6 s → ~0.45 s` (`100%` exact `spaces-cosine-v2` labels) |
| **5** | [`Phase_5.md`](./Phase_5.md) | Two-phase HTTP `/v1/recommend` (concurrent WAL read snapshot + pure-CPU scoring + `< 0.5 ms` optimistic `BEGIN IMMEDIATE` watermark commit), read/write split in `rollout.py`, `threading.local()` VW workspace cache | `rollout.py`, `ranking.py`, `engine.py`, `api.py` | **Multi-core throughput `10 → 150–350+ req/s`** at `100k` docs; zero read-to-write SQLite lock upgrade hazards |
| **6** | [`Phase_6.md`](./Phase_6.md) | Zero-dependency spherical `IVF-Flat` index (`K = √M` centroids, contiguous cluster-ordered `<f2` rows, `< 1.5%` extra RAM, unbiased `4,096`-row cone sketch, per-reference + negative + discovery union probing) | `retrieval.py`, `engine.py`, `evals/bench.py` | **`1,000,000`-doc p50 `~8–18 ms`** (`≥ 99.5%` top-64 recall vs exact scan, `< 900 MiB` RAM for `1M × 384-d`) |

---

## Non-Negotiable Global Rules for Codex

1. **Zero New Runtime Dependencies**:
   - Do **not** add `faiss`, `hnswlib`, `usearch`, `pyarrow`, `numba`, `cython`, or any C/Rust build step to `pyproject.toml`. Keep `tiny-rec` a pure-Python `py3-none-any` wheel (`~210 KB`) using only existing dependencies (`numpy`, `scipy`, `scikit-learn`, `vowpalwabbit==9.11.9`, `fastapi`, `uvicorn`, `jsonschema`, `rfc3339-validator`, `PyYAML`) and Python 3.11 stdlib.
2. **On-Disk SQLite Binary Compatibility (`<f4` on disk, `<f2 + inv_norm` in RAM)**:
   - **Never** change `vectors.encode()` or the on-disk `<f4` / `<i8` format inside `documents.vectors`. Existing `.sqlite` databases, SHA-256 request/document fingerprints, `tiny-rec claim-legacy`, and `0.1 → 1.0` upgrades must continue to work transparently.
   - Quantization to `float16` (`<f2`) + per-row `<f4` `inv_norm` happens **only when loading into in-memory `CatalogSegment` matrices** (`vector_dtype="float16"` by default, with `vector_dtype="float32"` supported via `Engine(vector_dtype=...)`, `create_app(..., vector_dtype=...)`, and `tiny-rec serve --vector-dtype`).
3. **Never Break Public HTTP or Embedded Python Contracts**:
   - All five `/v1/*` endpoints and schemas in `src/tiny_rec/openapi.yaml` must keep identical request/response shapes, HTTP status codes (`200`, `400`, `401`, `403`, `404`, `409`, `503`), and error `code` strings.
   - Public Python exports (`tiny_rec.create_app`, `tiny_rec.Engine`, `tiny_rec.Failure`) and embedded transactional calls (`core.document(db, ...)`, `core.catalog(db, app)`, `core.recommend(db, app, body, now)`, `engine.write_policy(db, ...)`, `engine.ingest(db, ...)`) must continue to work identically.
   - Legacy/external callers that inspect `snapshot.docs`, `snapshot.public_docs`, `snapshot.spaces`, `snapshot.indexes`, `feed.clusters(docs, options)`, `ranking.rank(docs, ...)`, or `evals/ledger.py` must continue to work seamlessly.
4. **Preserve Exact Quality, Determinism & Audit Schemas**:
   - `decisions.audit` JSON keys (`feed`, `retrieval`, `candidates`, `slots`, `shared`, `feature_version`, `model_version`, `logistic_version`, `embedding_spaces`, `query_counts`, `timing_ms`, `seed`) and `slots[*]` fields (`document_id`, `action_index`, `probability`, `entropy_bits`, `intent`, `support`, distance metrics) must remain intact.
   - Given the same database state and `(app, actor, request_id)` seed,recommendation draws must remain deterministic (`100%` reproducible).
   - No threshold in `evals/gates.json`, `evals/hybrid-gates.json`, or `evals/adaptive-gates.json` may be weakened.

---

## Mandatory Verification Gate (Run at the End of Every Phase)

Run all of the following commands from the repository root after completing each phase (using `/tmp` for ephemeral eval outputs so tracked files stay clean):

```sh
# 1. Full unit & integration test suite (151 baseline tests + new phase tests)
uv run --locked --group eval pytest -q

# 2. Linting and static type checking
uvx ruff check src evals examples simulations tests
uvx ty check src evals examples simulations tests

# 3. Offline quality & retrieval regression gates (when Granite ONNX is cached locally)
uv run --locked --group eval python -m evals cases --gates evals/gates.json --output /tmp/cases.json
uv run --locked --group eval python -m evals hybrid --gates evals/hybrid-gates.json --output /tmp/hybrid.json
uv run --locked --group eval python -m evals adaptive --split validation --gates evals/adaptive-gates.json --output /tmp/adaptive-val.json
uv run --locked --group eval python -m evals adaptive --split test --gates evals/adaptive-gates.json --output /tmp/adaptive-test.json

# 4. Wheel packaging sanity check & clean working tree check
uv build
git status --short
```
