"""Check optimized ranking against the unblocked, stably sorted reference."""

import json
import statistics
import tracemalloc
from contextlib import closing
from itertools import islice

import numpy as np
import pytest

from tiny_rec import engine, feed, ranking, retrieval, store, vectors


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "catalog.sqlite"
    store.initialize(path)
    with closing(store.connect(path)) as conn:
        yield conn


@pytest.mark.parametrize("n", [4001, 4096, 20_000, 25_000, 100_000])
def test_cone_baseline_is_exact(n):
    rng = np.random.default_rng(n)
    shape = (n, 16)
    for sample in (
        rng.random(shape, dtype=np.float32),
        np.clip(rng.normal(0.71, 0.06, shape), 0, 1).astype(np.float32),
        np.zeros(shape, np.float32),
        np.ones(shape, np.float32),
        rng.uniform(0.85, 1, shape).astype(np.float32),
        rng.integers(0, 6, shape).astype(np.float32) / 5,
    ):
        expected = np.minimum(0.78, np.quantile(sample, 0.30, axis=0))
        np.testing.assert_array_equal(retrieval._cone_baseline_30(sample), expected)


def test_cone_quantile_across_empty_bins():
    # Split the two interpolation endpoints between distant buckets. In the
    # second column the upper endpoint is even in the overflow bucket.
    sims = np.empty((25_000, 2), np.float32)
    sims[:7500] = [0.127, 0.39]
    sims[7500:] = [0.652, 0.87]
    expected = np.minimum(0.78, np.quantile(sims, 0.30, axis=0))
    np.testing.assert_array_equal(retrieval._cone_baseline_30(sims), expected)


def test_merged_multipart_document_spans_three_dense_tiles():
    # Keep a maximum from each end of the long middle document. A document
    # before it and a document after it belong to the other physical index.
    base = retrieval.DenseIndex(
        None, np.array([[-1, 0], [1, 1], [0, -1]], dtype=np.float32), None
    )
    parts = np.full((2 * retrieval.TILE + 5, 2), -1, np.float32)
    parts[0, 0] = parts[-1, 1] = 1
    delta = retrieval.DenseIndex(None, parts, np.array([0], dtype=np.int32))
    groups = (
        (base, np.array([0, 2]), np.array([0, 2])),
        (delta, np.array([1]), np.array([0])),
    )
    scores = retrieval._dense_scores(groups, np.eye(2, dtype=np.float32))
    np.testing.assert_array_equal(scores, [[-1, 0], [1, 1], [0, -1]])


def test_signed_sparse_postings_with_reordered_mask():
    huge = 2**63 - 1
    rows = [[{1: -3.0}, {2: -5.0}], [{huge: 8.0}], [{1: -4.0, huge: -2.0}]]
    docs = {
        str(i): {"id": str(i), "blocks": {"s": vectors.Block("sparse", parts)}}
        for i, parts in enumerate(rows)
    }
    index = retrieval.build_indexes(docs, {"s": ("sparse", 0)})["s"]
    queries = [({huge: -3.0, 1: 2.0, 2: 1.0}, 1.0), ({900: 7.0}, -1.0)]
    actual = retrieval.sparse_scores(index, np.array([2, 0]), queries)
    np.testing.assert_array_equal(actual, [[-2.0, 0.0], [-5.0, 0.0]])


def _populate(db, core, n, width, *, cone=0.0, skew=False):
    """Bulk-load unique dense rows in bounded batches outside the timed calls."""
    rng = np.random.default_rng(147)

    def rows():
        for start in range(0, n, 2048):
            block = vectors.unit(rng.normal(cone, size=(min(2048, n - start), width)))
            if cone and not start:
                block[0] = vectors.unit([[-1] * width])[0]
            for i, row in enumerate(block, start):
                group = i % (2 if skew and i < n * 3 // 4 else 128)
                body = {
                    "visibility": "public",
                    "metadata": {"cluster": f"g{group}", "tags": [str(i % 7), "all"]},
                }
                yield f"d{i:06}", store.packed(body), row.tobytes(), layout

    layout = store.packed([["dense", "dense", width, [1]]])
    with db:
        db.execute(
            "INSERT INTO embedding_spaces VALUES ('app','dense','dense',?)", (width,)
        )
        db.execute("INSERT INTO catalogs VALUES ('app',1)")
        db.executemany(
            """INSERT INTO documents(app,id,revision,fingerprint,body,vectors,length,vector_layout)
               VALUES ('app',?,1,'',?,?,0,?)""",
            rows(),
        )
    return core.catalog(db, "app")


def test_pooling_matches_full_array_calculation(db):
    # Exercise parallel and serial pooling, a partial tile and two batches
    # of each sign. Keep the original dtype behavior of NumPy's quantile.
    n = 33_003
    snap = _populate(db, engine.Engine(), n, 16, cone=1.0)
    bank = snap.indexes["dense"]
    matrix = bank.matrix.astype(np.float32)
    rng = np.random.default_rng(14)
    queries = vectors.unit(rng.normal(1.0, size=(70, 16)))
    weights = rng.uniform(0.1, 1.0, len(queries))
    weights[35:] *= -1
    refs = list(zip(queries, weights, strict=True))
    signal = retrieval.score(
        snap.public_docs, np.arange(n), "dense", refs, snap.indexes
    )

    raw = np.full(n, -np.inf)

    def batches(offset):
        for start in range(offset, offset + 35, 32):
            batch = slice(start, min(start + 32, offset + 35))
            # BLAS can round float32 dots differently for different row counts.
            # Match the input tile shapes, then pool the entire array independently.
            sims = np.vstack([
                matrix[i : i + retrieval.TILE] @ queries[batch].T
                for i in range(0, n, retrieval.TILE)
            ])
            sims *= bank.inv_norms[:, None]
            np.maximum(raw, sims.max(axis=1), out=raw)
            unit = np.clip(sims, 0, 1)
            base = np.minimum(0.78, np.quantile(unit, 0.30, axis=0))
            adjusted = np.maximum(0.0, unit - base) / np.maximum(1e-6, 1.0 - base)
            yield weights[batch], unit, adjusted

    best = np.zeros(n)
    max_unit = np.zeros(n)
    max_pos = np.full(n, -np.inf)
    denom, numer = np.zeros(n), np.zeros(n)
    for w, unit, adj in batches(0):
        max_unit = np.maximum(max_unit, unit.max(axis=1))
        best = np.maximum(best, (adj * w).max(axis=1))
        new = np.maximum(max_pos, adj.max(axis=1))
        rescale = np.exp((max_pos - new) / 0.06)
        gates = np.exp((adj - new[:, None]) / 0.06) * w
        denom = denom * rescale + gates.sum(axis=1)
        numer = numer * rescale + (gates * adj).sum(axis=1)
        max_pos = new
    positive = 0.6 * best + 0.4 * numer / np.maximum(1.0, denom)
    max_neg = np.zeros(n)
    penalty = np.zeros(n)
    for w, unit, adj in batches(35):
        max_neg = np.maximum(max_neg, adj.max(axis=1))
        excess = np.maximum(0.0, adj - 0.5 * max_pos[:, None])
        effective = np.where(unit >= max_unit[:, None], adj, adj * excess)
        penalty = np.minimum(penalty, (effective * w).min(axis=1))
    positive = np.where(max_neg > max_pos, positive * (1 - max_neg), positive)
    assert raw[0] < 0 and signal.similarity[0] == 0
    np.testing.assert_array_equal(signal.raw, raw)
    np.testing.assert_array_equal(signal.similarity, raw.clip(0, 1))
    np.testing.assert_array_equal(signal.positive, positive)
    np.testing.assert_array_equal(signal.negative, penalty)


def _reference_shortlist(docs, order, scores, selection, limit, budget):
    options = selection.options
    ordered = sorted(order, key=lambda i: -scores[i])
    if options.prefer_unseen:
        ordered.sort(key=lambda i: selection.known(docs[i]["id"]))
    reserved = []
    if len(selection.interests) > 1:
        for group, (_, center) in selection.interests.items():
            best, best_sim = None, 0.0
            for i in ordered:
                doc = docs[i]
                sim = vectors.similarity(doc["center"], center, options.space_weights)
                if selection.groups[doc["id"]] == group or (
                    sim is not None and sim >= options.interest_similarity
                ):
                    best = i
                    break
                if sim is not None and sim > best_sim:
                    best, best_sim = i, sim
            if best is not None:
                reserved.append(best)

    def novel():
        for i in ordered:
            if not selection.known(docs[i]["id"]):
                matched, score = feed.interest_match(docs[i], selection)
                if not matched and score is not None:
                    yield i

    reserved.extend(islice(novel(), selection.discovery_count(limit)))
    if options.diverse:
        leaders = {}
        for i in [*reserved, *ordered]:
            leaders.setdefault(selection.groups[docs[i]["id"]], i)
            if len(leaders) == limit:
                break
        reserved = [*leaders.values(), *reserved]
    return list(dict.fromkeys([*reserved, *ordered]))[:budget]


def test_shortlist_matches_stable_order_and_rng(db, monkeypatch):
    core = engine.Engine()
    n = 2000
    base = _populate(db, core, n, 17, skew=True)
    rng = np.random.default_rng(38)
    with db:
        for i in range(0, n, 79):
            core.document(
                db,
                "app",
                f"d{i:06}",
                2,
                {
                    "visibility": "public",
                    "metadata": {"cluster": "delta", "tags": ["changed", "all"]},
                    "parts": [
                        {"space_id": "dense", "vector": rng.normal(size=17).tolist()}
                    ],
                },
            )
    merged = core.catalog(db, "app")
    assert merged.delta is not None

    # Inject scores at the retrieval boundary to stress exact ties independently
    # of floating-point scoring. The real adjustment and shortlist code runs.
    def rank_scores(docs, refs, indexes, options, budget, order, adjust, shortlist):
        np.testing.assert_array_equal(adjust, expected_adjust)
        return prior + adjust, order, {}

    monkeypatch.setattr(retrieval, "rank_scores", rank_scores)
    for snapshot in (base, merged):
        docs = snapshot.public_docs
        _, groups = feed.inventory(
            db, "app", docs, snapshot.generation, feed.Settings(), {}
        )
        records = [
            {"id": d["id"], "center": dict(d["center"]), "metadata": d["metadata"]}
            for d in docs
        ]
        for trial in range(25):
            ids = [records[i]["id"] for i in rng.permutation(n)]
            cold = trial % 5 == 0
            limit = int(rng.integers(4, 21))
            options = feed.Settings(
                diverse=trial % 2 == 0,
                prefer_unseen=trial % 4 < 2,
                exploration=(0.0, 0.2, 0.5)[trial // 3 % 3],
                recent_seconds=100,
            )
            interests = {}
            for j in range(0 if cold else 1 + trial % 3):
                if j == 0:
                    interests[groups[ids[0]]] = (
                        1.0,
                        dict(snapshot.docs[ids[0]]["center"]),
                    )
                elif j == 2:
                    # A guaranteed cosine hit without a matching group label.
                    interests["query:2"] = (1.0, dict(snapshot.docs[ids[2]]["center"]))
                else:
                    query = vectors.unit(rng.normal(size=(1, 17)))[0]
                    interests[f"query:{j}"] = (1.0, {"dense": query})
            # Include a case with fewer unseen documents than the pool size.
            seen = {
                key: (1, float(rng.integers(0, 200)))
                for key in ids[: n - 12 if trial == 16 else 90]
            }
            selection = feed.Selection(
                groups,
                options,
                interests,
                seen,
                set(ids[50:110]),
                set(ids[80:100]),
                now=200,
            )
            prior = rng.integers(-3, 4, n) / 4
            if cold:
                prior.fill(0)
                seen.clear()
            elif trial % 5 == 2:
                prior = rng.normal(size=n)
            elif trial % 5 == 3:
                # All high scores in just two clusters, forcing a wider leader search.
                # Trial 18 is diverse, with no reserved interests or discovery.
                prior = np.array(
                    [float(groups[d["id"]] in ("tag:g0", "tag:g1")) for d in records]
                )
            context = {
                "lang": "changed" if trial % 3 == 0 else str(trial % 7),
                "topic": f"g{trial % 4}",
            }
            matches = (
                {}
                if cold
                else {
                    "lang": {"document_field": "tags", "boost": 0.25},
                    "topic": {"document_field": "cluster", "boost": 0.125},
                }
            )
            expected_adjust = np.array(
                [
                    ranking._context_score(d["metadata"], context, matches)
                    for d in records
                ]
            )
            if options.prefer_unseen:
                for i, d in enumerate(records):
                    if d["id"] in seen and 200 - seen[d["id"]][1] <= 100:
                        expected_adjust[i] -= 0.35
            expected_rng = np.random.default_rng(trial)
            actual_rng = np.random.default_rng(trial)
            expected = _reference_shortlist(
                records,
                expected_rng.permutation(n),
                prior + expected_adjust,
                selection,
                limit,
                ranking.MAX_CANDIDATES,
            )
            _, selected = ranking._pool(
                docs,
                {},
                context,
                matches,
                limit,
                actual_rng,
                selection,
                snapshot.indexes,
                {},
            )
            assert [d["id"] for d in selected] == [records[i]["id"] for i in expected]
            assert actual_rng.bit_generator.state == expected_rng.bit_generator.state


def test_shortlist_compares_scalar_cosine_at_threshold(db):
    n = 2000
    snapshot = _populate(db, engine.Engine(), n, 17)
    docs = snapshot.public_docs
    centers = [dict(doc["center"]) for doc in docs]
    query = centers[0]
    scores = [vectors.similarity(center, query, None) for center in centers]
    runner = max(range(1, n), key=lambda i: scores[i])
    # Both qualifying documents follow the initial prefix. The better
    # cosine comes last so a one-ULP threshold change swaps the winner.
    order = np.array([i for i in range(1, n) if i != runner] + [runner, 0])
    _, groups = feed.inventory(
        db, "app", docs, snapshot.generation, feed.Settings(), {}
    )
    threshold = scores[runner]
    # No hit for this interest. Reserve its highest positive cosine instead.
    axis = np.zeros(17, np.float32)
    axis[-1] = 1
    fallback = max(range(n), key=lambda i: centers[i]["dense"][-1])
    assert 0 < centers[fallback]["dense"][-1] < threshold
    interests = {"query": (1.0, query), "other": (1.0, {"dense": axis})}
    for cutoff, expected in ((threshold, runner), (np.nextafter(threshold, 1.0), 0)):
        options = feed.Settings(
            interest_similarity=cutoff, diverse=False, exploration=0
        )
        selection = feed.Selection(groups, options, interests)
        chosen = ranking._shortlist(docs, order, np.zeros(n), selection, 10, 64)
        assert list(chosen[:2]) == [expected, fallback]


def test_reusing_inventory_for_reversed_and_sliced_catalogs(db):
    snap = _populate(db, engine.Engine(), 420, 17)
    options = feed.Settings(diverse=False, exploration=0, interest_similarity=1.0)
    docs = snap.public_docs
    _, groups = feed.inventory(db, "app", docs, snap.generation, options, {})
    query = dict(docs[0]["center"])
    interests = {groups[docs[i]["id"]]: (1.0, query) for i in (1, 2)}
    selection = feed.Selection(groups, options, interests)
    for view in (docs[::-1], docs[1:]):
        order = np.arange(len(view))
        scores = np.zeros(len(view))
        expected = _reference_shortlist(view, order, scores, selection, 10, 64)
        assert ranking._shortlist(view, order, scores, selection, 10, 64) == expected


def test_mixed_interest_dtypes_preserve_each_dot_product(db):
    docs = _populate(db, engine.Engine(), 400, 17).public_docs
    query = docs[0]["center"]["dense"]
    # Promoting both interests to double can move a float32 hit below
    # the threshold. Put such a candidate first and the exact match second.
    row = next(
        i
        for i, doc in enumerate(docs[1:], 1)
        if float(doc["center"]["dense"] @ query)
        > max(0, doc["center"]["dense"] @ query.astype(float))
    )
    cutoff = float(docs[row]["center"]["dense"] @ query)
    options = feed.Settings(interest_similarity=cutoff, diverse=False, exploration=0)
    interests = {
        "first": (1.0, {"dense": query}),
        "second": (1.0, {"dense": query.astype(float)}),
    }
    selection = feed.Selection(feed.clusters(docs, options), options, interests)
    order = np.arange(len(docs))
    order[0], order[row] = row, 0
    chosen = ranking._shortlist(docs, order, np.zeros(len(docs)), selection, 10, 64)
    assert chosen[0] == row


def test_warm_hidden_item_and_allowlist(db, check_timing):
    core = engine.Engine()
    with db:
        engine.write_policy(db, "app", "home", {"revision": 1, "actions": {}})
        db.execute(
            "INSERT INTO states VALUES ('app','user:reader','d025000','hide',1,1,0,1)"
        )
    snapshot = _populate(db, core, 50_000, 384)

    def draw(i, eligibility):
        req = {
            "actor": {"kind": "user", "id": "reader"},
            "request_id": str(i),
            "surface": "home",
            "limit": 10,
            "eligibility": eligibility,
            "seed_document_ids": [f"d{j:06}" for j in range(16)],
        }
        with db:
            core.recommend(db, "app", req, 1000)
        audit = json.loads(
            db.execute(
                "SELECT audit FROM decisions WHERE request_id=?", (str(i),)
            ).fetchone()[0]
        )
        assert audit["retrieval"]["reference_count"] == 16
        assert all(c["document_id"] != "d025000" for c in audit["candidates"])
        return audit

    public = {"mode": "public"}
    assert draw(0, public)["retrieval"]["scored"]["dense"] == 49_999
    times = [draw(i, public)["timing_ms"]["before_decision_write"] for i in range(1, 8)]
    check_timing("50k warm retrieval p50", statistics.median(times), 25.0)

    # Trace separately from the latency measurement. A single gathered copy
    # of the full float16 bank would exceed the budget for either request.
    allowed = [f"d{j:06}" for j in range(0, 50_000, 100)]
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        baseline = tracemalloc.get_traced_memory()[0]
        draw(8, public)
        audit = draw(9, {"mode": "allowlist", "document_ids": allowed})
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    assert peak - baseline < snapshot.indexes["dense"].matrix.nbytes
    assert audit["retrieval"]["scored"]["dense"] == 499
    assert {c["document_id"] for c in audit["candidates"]} <= set(allowed)
