"""A missing representation and an unprobed IVF list have different meanings."""

from contextlib import closing

import numpy as np
import pytest

from tiny_rec import engine, feed, retrieval, store, vectors

COUNT = 4000


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    path = tmp_path_factory.mktemp("hybrid") / "ivf.sqlite"
    store.initialize(path)
    bank = vectors.unit(np.random.default_rng(7).normal(size=(COUNT, 12)))

    axes = np.eye(2, dtype=np.float32)

    def rows():
        for i, vector in enumerate(bank):
            topic = axes[0] if i < 2400 else axes[1]
            yield (
                f"d{i:04}",
                *vectors.encode(
                    {
                        "dense": vectors.Block("dense", [vector]),
                        "terms": vectors.Block("sparse", [{i: 9.0}]),
                        "tokens": vectors.Block("multivector", [axes[1:]]),
                        "topics": vectors.Block("dense", [topic]),
                    }
                ),
            )
        yield (
            "late-only",
            *vectors.encode({"tokens": vectors.Block("multivector", [axes[:1]])}),
        )

    with closing(store.connect(path)) as db:
        with db:
            db.execute("INSERT INTO catalogs VALUES ('app',1)")
            db.executemany(
                """INSERT INTO documents(app,id,revision,body,vectors,vector_layout,length)
                   VALUES ('app',?,1,'{"visibility":"public"}',?,?,0)""",
                rows(),
            )
        return engine.Engine(ivf_min_docs=256).catalog(db, "app"), bank


def _rank(snapshot, refs, *, weights=None, mode="cascade", reuse=None):
    docs = snapshot.public_docs
    return retrieval.rank_scores(
        docs,
        refs,
        snapshot.indexes,
        feed.Settings(retrieval_mode=mode, space_weights=weights),
        64,
        np.arange(len(docs)),
        np.zeros(len(docs)),
        lambda ids, scores: retrieval._top_k_stable(ids, scores[ids], 64),
        reuse=reuse,
    )


@pytest.mark.parametrize("weight", [-1.0, 1.0])
@pytest.mark.parametrize("reuse", [False, True])
def test_sparse_hit_keeps_dense_evidence_and_weight(catalog, weight, reuse):
    snapshot, bank = catalog
    refs = {"dense": [(bank[0], weight)]}
    _, _, solo = _rank(snapshot, refs)
    skipped = np.setdiff1d(np.arange(COUNT), solo["dense"].indices)
    assert len(skipped)
    # Give a document just outside the dense probes an overwhelming sparse
    # match. Its 1% channel must never become 100% of the fused score.
    row = int(skipped[np.argmax(bank[skipped] @ bank[0])])
    refs["terms"] = [({row: 5.0}, 1.0)]
    weights = {"dense": 99.0, "terms": 1.0}
    expected, _, _ = _rank(snapshot, refs, weights=weights, mode="exact")
    scores, candidates, signals = _rank(
        snapshot, refs, weights=weights, reuse=solo if reuse else None
    )
    assert row in candidates
    evidence = retrieval.evidence([row], signals)[row]
    assert evidence.keys() == {"dense", "terms"}
    assert scores[row] == pytest.approx(expected[row], abs=2e-6)
    if weight < 0:
        assert scores[row] < 0 and evidence["dense"]["negative"] < 0


def test_maxsim_only_row_is_admitted_without_admitting_unprobed_rows(catalog):
    snapshot, bank = catalog
    refs = {
        "dense": [(bank[0], 1.0)],
        "tokens": [(np.array([[1.0, 0.0]], np.float32), 1.0)],
    }
    scores, candidates, signals = _rank(snapshot, refs)
    dense = signals["dense"].indices
    late = signals["tokens"].indices
    assert len(dense) < COUNT
    assert len(late) < len(dense)
    assert set(late) == set(candidates)
    # The last row is the sole genuinely missing dense representation.
    assert set(candidates) - set(dense) == {COUNT}
    assert scores[COUNT] == 1.0
    assert retrieval.evidence([COUNT], signals)[COUNT].keys() == {"tokens"}


def test_duplicate_centroids_do_not_steal_negative_probes(catalog):
    snapshot, _ = catalog
    # Only two lists are populated. Empty lists can have identical centroids
    # and consume every nearest probe even while the reserve meets its target.
    refs = {"topics": [(np.array([0.0, 1.0], np.float32), -1.0)]}
    scores, _, signals = _rank(snapshot, refs)
    np.testing.assert_array_equal(signals["topics"].indices, np.arange(COUNT))
    np.testing.assert_array_equal(scores[2400:COUNT], -1.0)
