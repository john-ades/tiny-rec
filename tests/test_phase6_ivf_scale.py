"""End-to-end IVF recall, evidence and eligibility on a clustered dense catalog."""

from contextlib import closing

import numpy as np
import pytest
from test_phase3_vectorized_retrieval import _populate

from tiny_rec import engine, feed, retrieval, store, vectors

N, WIDTH = 4000, 384
ACTOR = {"kind": "user", "id": "reader"}
DISLIKED, TWIN = "d0021", "d0051"


@pytest.fixture
def catalog(tmp_path):
    # All 30 topics share a cone, with additional overlap inside each family
    # of ten. Interleave topics so physical row order cannot stand in for IDs.
    rng = np.random.default_rng(401)
    topics = np.arange(30)
    centers = np.zeros((30, WIDTH))
    centers[:, 0] = 0.72
    centers[topics, 1 + topics // 10] = 0.4
    centers[topics, 4 + topics] = 0.57
    centers = vectors.unit(centers)
    rows = vectors.unit(centers[np.arange(N) % 30] + rng.normal(0, 0.014, (N, WIDTH)))
    # The planted twins are in a different family from the main interests.
    rows[51] = rows[21]
    path = tmp_path / "ivf.sqlite"
    store.initialize(path)
    core = engine.Engine(ivf_min_docs=256)
    with closing(store.connect(path)) as db:
        with db:
            for mode in ("cascade", "exact"):
                engine.write_policy(
                    db,
                    "app",
                    mode,
                    {
                        "revision": 1,
                        "feed": {"retrieval_mode": mode, "diverse": True},
                        "actions": {
                            "dislike": {
                                "kind": "state",
                                "key": "hide",
                                "control": "hide",
                                "weight": -1.0,
                            }
                        },
                    },
                )
            db.execute("INSERT INTO catalogs VALUES ('app',1)")
            db.execute(
                "INSERT INTO embedding_spaces VALUES ('app','dense','dense',?)",
                (WIDTH,),
            )
            layout = store.packed([["dense", "dense", WIDTH, [1]]])
            bodies = [
                store.packed(
                    {"visibility": "public", "metadata": {"cluster": f"topic-{i}"}}
                )
                for i in topics
            ]
            db.executemany(
                """INSERT INTO documents(app,id,revision,fingerprint,body,vectors,length,vector_layout)
                   VALUES ('app',?,1,'',?,?,0,?)""",
                (
                    (f"d{i:04}", bodies[i % 30], row.tobytes(), layout)
                    for i, row in enumerate(rows)
                ),
            )
        assert core.catalog(db, "app").indexes["dense"].ivf is not None
        yield db, core, centers


def _draw(db, core, queries, mode="cascade", *, key="ivf", allowed=None):
    request = {
        "actor": ACTOR,
        "request_id": key,
        "surface": mode,
        "seed_vectors": [{"space_id": "dense", "vector": q.tolist()} for q in queries],
        "eligibility": {"mode": "public"}
        if allowed is None
        else {"mode": "allowlist", "document_ids": allowed},
        "limit": 10,
    }
    result = core.recommend(db, "app", request, 1000)
    audit = store.loads(
        db.execute("SELECT audit FROM decisions WHERE request_id=?", (key,)).fetchone()[
            0
        ]
    )
    assert [i["document_id"] for i in result["items"]] == [
        s["document_id"] for s in audit["slots"]
    ]
    return audit


def _scores(snapshot, docs, refs, mode="cascade"):
    n = len(docs)
    scores, candidates, channels = retrieval.rank_scores(
        docs,
        {"dense": refs},
        snapshot.indexes,
        feed.Settings(retrieval_mode=mode),
        64,
        np.arange(n),
        np.zeros(n),
        None,
    )
    signal = channels["dense"]
    assert np.all(np.diff(signal.indices) > 0)
    assert 0 <= signal.indices[0] <= signal.indices[-1] < n
    assert set(candidates) == set(signal.indices)
    return scores, signal


def _ids(cards):
    return {card["document_id"] for card in cards}


@pytest.mark.parametrize("hobbies", [[0], [0, 4, 12]])
def test_exact_parity_and_cascade_recall(catalog, hobbies):
    db, core, centers = catalog
    queries = centers[hobbies]
    reference = engine.Engine(ivf_min_docs=10**9)
    reference.catalog(db, "app")
    # Roll back each reference draw so the next engine sees the identical
    # seed and profile without taking the idempotent replay path.
    expected = _draw(db, reference, queries, "exact")
    db.rollback()
    exact = _draw(db, core, queries, "exact")
    db.rollback()
    assert exact["retrieval"]["scored"]["dense"] == N
    for name in ("candidates", "slots", "retrieval"):
        assert exact[name] == expected[name]

    approx = _draw(db, core, queries)
    assert 64 <= approx["retrieval"]["scored"]["dense"] < N
    assert len(approx["slots"]) == len(exact["slots"]) == 10
    assert len(approx["candidates"]) == len(exact["candidates"]) == 64
    for name, target in (("slots", 0.99), ("candidates", 0.98)):
        truth = _ids(exact[name])
        assert len(truth & _ids(approx[name])) / len(truth) >= target
    for audit in (exact, approx):
        clusters = {
            audit["candidates"][slot["action_index"]]["cluster"]
            for slot in audit["slots"]
        }
        assert len(clusters) == 10
        assert all(f"tag:topic-{i}" in clusters for i in hobbies)
        assert any(slot["intent"] == "discovery" for slot in audit["slots"])
    assert [s["intent"] for s in approx["slots"]] == [
        s["intent"] for s in exact["slots"]
    ]

    # The sketch covers this entire catalog. Every probed score should
    # receive the same cone correction as the exhaustive draw.
    snap = core.catalog(db, "app")
    refs = [(q, 1.0) for q in queries]
    truth, _ = _scores(snap, snap.public_docs, refs, "exact")
    _, signal = _scores(snap, snap.public_docs, refs)
    assert len(signal.indices) < N
    np.testing.assert_allclose(signal.score, truth[signal.indices], atol=2e-6)
    for k, target in ((10, 0.99), (64, 0.98)):
        baseline = set(np.argsort(-truth, kind="stable")[:k])
        ranked = signal.indices[np.argsort(-signal.score, kind="stable")[:k]]
        assert len(baseline.intersection(ranked)) / k >= target


def test_weaker_hobby_gets_its_own_probes(catalog):
    db, core, centers = catalog
    snap = core.catalog(db, "app")
    # The strongest interest alone has 134 matches, enough to fill the
    # entire shortlist twice. Each hobby still needs its best local results.
    refs = [(centers[0], 1.0), (centers[4], 0.8), (centers[21], 0.7)]
    truth, _ = _scores(snap, snap.public_docs, refs, "exact")
    scores, signal = _scores(snap, snap.public_docs, refs)
    assert len(signal.indices) < N
    for topic in (0, 4, 21):
        local = np.arange(topic, N, 30)
        best = local[np.argsort(-truth[local])[:10]]
        assert np.isin(best, signal.indices).all()
        np.testing.assert_allclose(scores[best], truth[best], atol=2e-6)


@pytest.mark.parametrize("hobbies", [[], [0, 4]])
def test_hidden_dislike_reaches_its_twin(catalog, hobbies):
    db, core, centers = catalog
    with db:
        result = engine.ingest(
            db,
            "app",
            {
                "actor": ACTOR,
                "surface": "cascade",
                "policy_revision": 1,
                "events": [
                    {
                        "event_id": "negative",
                        "document_id": DISLIKED,
                        "action": "dislike",
                        "value": True,
                        "state_revision": 1,
                        "occurred_at": "1970-01-01T00:16:40Z",
                    }
                ],
            },
            {"events"},
            1000,
        )
    assert result["results"][0]["status"] == "accepted"
    snap = core.catalog(db, "app")
    docs = snap.select(snap.public, {DISLIKED})
    queries = centers[hobbies]
    refs = [(q, 1.0) for q in queries] + [
        (snap.docs[DISLIKED]["center"]["dense"], -1.0)
    ]
    scores, signal = _scores(snap, docs, refs)
    assert len(signal.indices) < len(docs)
    (twin,) = docs.positions([TWIN])
    assert scores[twin] < -0.7
    assert (
        retrieval.evidence([twin], {"dense": signal})[twin]["dense"]["negative"] < -0.7
    )
    with db:
        for seed in range(30):
            audit = _draw(db, core, queries, key=f"negative-{seed}")
            assert audit["retrieval"]["reference_count"] == len(refs)
            assert audit["retrieval"]["scored"]["dense"] == len(signal.indices)
            assert len(audit["slots"]) == 10
            assert DISLIKED not in _ids(audit["candidates"])
            assert TWIN not in _ids(audit["slots"])


def test_narrow_allowlist_uses_exact_scores(catalog):
    db, core, centers = catalog
    allowed = [f"d{i:04}" for i in range(0, N, 80)]
    exact = _draw(db, core, centers[:2], "exact", allowed=allowed)
    db.rollback()
    cascade = _draw(db, core, centers[:2], allowed=allowed)
    assert cascade["retrieval"]["scored"]["dense"] == len(allowed) == 50
    assert _ids(cascade["candidates"]) == set(allowed)
    assert cascade["candidates"] == exact["candidates"]
    assert cascade["slots"] == exact["slots"]


def test_delta_is_scored_before_compaction(catalog):
    db, core, centers = catalog
    snap = core.catalog(db, "app")
    query = centers[0]
    with db:
        core.document(db, "app", "d0150", 2, None)
        core.document(
            db,
            "app",
            "d0000",
            2,
            {
                "visibility": "public",
                "metadata": {"cluster": "changed"},
                "parts": [{"space_id": "dense", "vector": (-query).tolist()}],
            },
            999,
        )
        core.document(
            db,
            "app",
            "d1500-new",
            1,
            {
                "visibility": "public",
                "metadata": {"cluster": "new"},
                "parts": [{"space_id": "dense", "vector": query.tolist()}],
            },
            999,
        )
    updated = core.catalog(db, "app")
    assert updated.base is snap.base and updated.delta.n == 2
    docs = updated.public_docs
    scores, signal = _scores(updated, docs, [(query, 1.0)])
    assert len(signal.indices) < N
    # The amended document is now opposite the query. Its old base row
    # must disappear, but the new delta row still needs full evidence.
    assert docs[0]["id"] == "d0000"
    assert signal.indices[0] == 0 and signal.raw[0] < -0.99
    assert docs[scores.argmax()]["id"] == "d1500-new"
    assert "d0150" not in updated.docs
    truth, _ = _scores(updated, docs, [(query, 1.0)], "exact")
    np.testing.assert_allclose(signal.score, truth[signal.indices], atol=2e-6)
    audit = _draw(db, core, [query])
    assert audit["slots"][0]["document_id"] == "d1500-new"
    assert audit["retrieval"]["scored"]["dense"] == len(signal.indices)


def test_selective_filter_expands_probes_and_resamples_eligible_rows(tmp_path):
    path = tmp_path / "selective.sqlite"
    store.initialize(path)
    with closing(store.connect(path)) as db:
        snap = _populate(db, engine.Engine(ivf_min_docs=256), 12_000, 16, cone=0.9)
    ivf = snap.indexes["dense"].ivf
    query = vectors.unit([[1] * 16])[0]
    # Construct an allowlist that rejects every initially probed list and
    # every sketch row. Both expansion and a fresh calibration are necessary.
    blocked = np.zeros(len(ivf.centroids), bool)
    blocked[np.argsort(-(ivf.centroids @ query))[:24]] = True
    blocked[np.linspace(0, len(blocked) - 1, 8, dtype=np.int32)] = True
    allowed = np.repeat(~blocked, np.diff(ivf.list_indptr))
    allowed[ivf.sketch_pos] = False
    ids = ivf.pos_to_doc_row[allowed][:4000]
    docs = snap.select({snap.base.ids[i] for i in ids}, set())
    assert len(docs) == 4000
    refs = [(query, 1.0)]
    exact, _ = _scores(snap, docs, refs, "exact")
    _, signal = _scores(snap, docs, refs)
    assert 3000 <= len(signal.indices) < len(docs)
    np.testing.assert_allclose(signal.score, exact[signal.indices], atol=2e-6)


def test_screened_reservations_keep_scalar_thresholds_and_ties(catalog):
    """Missing interests and discovery outside the initial score prefix."""
    from tiny_rec import ranking

    db, core, centers = catalog
    docs = core.catalog(db, "app").public_docs
    refs = [(v, 1.0) for v in centers[[0, 4, 12]]]
    options = feed.Settings(interest_similarity=0.97, exploration=0.5)
    # Use inventory codes for the production shortlist path.
    _, groups = feed.inventory(db, "app", docs, 1, options, {})
    interests = {
        f"tag:topic-{topic}": (1.0, {"dense": v})
        for topic, (v, _) in zip((0, 4, 12), refs, strict=True)
    }
    choice = feed.Selection(groups, options, interests)
    _, signal = _scores(core.catalog(db, "app"), docs, refs)
    assert signal.probe_units is not None
    rng = np.random.default_rng(42)
    order = rng.permutation(signal.indices)
    # Fill the initial prefix with only the first two topics, with many
    # equal scores. The third topic and novel slots both require expansion.
    scores = np.isin(np.arange(N) % 30, [0, 4]).astype(float)
    args = docs, order, scores, choice, 4, 16
    expected = ranking._shortlist(*args)
    assert ranking._shortlist(*args, screen=(signal, refs)) == expected
    assert any(i % 30 == 12 for i in expected)
    assert any(i % 30 not in (0, 4, 12) for i in expected)
