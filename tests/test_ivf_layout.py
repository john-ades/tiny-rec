"""The IVF reorder must leave document addressing and exhaustive scores intact."""

from math import isqrt

import numpy as np
import pytest

from tiny_rec import retrieval, vectors


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("partial", [False, True])
def test_ivf_physical_layout_and_legacy_scores(dtype, partial):
    # Cross multiple permutation tiles and sample only part of the space.
    count = retrieval.TILE * 2 + 37
    n = count + (count // 4 if partial else 0)
    rows = np.linspace(0, n - 1, count, dtype=np.int32)
    rng = np.random.default_rng(51)
    vectors_in = vectors.unit(rng.normal(size=(count, 17)))
    docs: dict[int, dict] = {i: {"id": str(i), "blocks": {}} for i in range(n)}
    for row, v in zip(rows, vectors_in, strict=True):
        docs[row]["blocks"]["d"] = vectors.Block("dense", [v])

    def build(threshold):
        return retrieval.build_indexes(
            docs, {"d": ("dense", 17)}, vector_dtype=dtype, ivf_min_docs=threshold
        )["d"]

    expected, index = build(count + 1), build(count)
    assert expected.ivf is None
    ivf = index.ivf
    assert ivf.ivf_min_docs == count
    assert index.matrix is index.centers
    assert index.inv_norms is index.center_inv_norms
    assert index.ids == expected.ids
    assert not index.matrix.flags.writeable
    assert not index.doc_to_pos.flags.writeable
    assert index.doc_to_pos.dtype == np.int32
    assert ivf.centroids.dtype == np.float32
    assert ivf.centroids.shape == (isqrt(count), 17)
    np.testing.assert_allclose(np.linalg.norm(ivf.centroids, axis=1), 1, atol=1e-6)
    for column in (ivf.list_indptr, ivf.pos_to_doc_row, ivf.sketch_pos):
        assert column.dtype == np.int32
        assert not column.flags.writeable
    assert not ivf.centroids.flags.writeable
    assert ivf.list_indptr[0] == 0 and ivf.list_indptr[-1] == count
    for lo, hi in zip(ivf.list_indptr[:-1], ivf.list_indptr[1:], strict=True):
        assert np.all(np.diff(ivf.pos_to_doc_row[lo:hi]) > 0)
    np.testing.assert_array_equal(
        ivf.pos_to_doc_row[ivf.sketch_pos],
        rows[np.linspace(0, count - 1, 4096, dtype=np.int32)],
    )
    np.testing.assert_array_equal(np.flatnonzero(index.doc_to_pos >= 0), rows)
    np.testing.assert_array_equal(
        index.doc_to_pos[ivf.pos_to_doc_row], np.arange(count)
    )
    positions = index.doc_to_pos[rows]
    np.testing.assert_array_equal(index.matrix[positions], expected.matrix)
    np.testing.assert_array_equal(
        index.get_center(positions), expected.get_center(np.arange(count))
    )
    # Regular Python dict documents take a different ID lookup path than
    # catalog views. Check signed scoring on a shuffled eligible subset.
    selected = rng.choice(rows, 1200, replace=False)
    refs = list(zip(vectors_in[:3], [1, 0.4, -1], strict=True))
    exact = retrieval.score(docs, selected, "d", refs, {"d": expected})
    scored = retrieval.score(docs, selected, "d", refs, {"d": index})
    for field in ("raw", "similarity", "positive", "negative"):
        np.testing.assert_array_equal(getattr(scored, field), getattr(exact, field))


def test_ivf_empty_lists_are_stable_and_multipart_stays_unpartitioned():
    v = np.array([1, 0], np.float32)
    docs = {
        i: {
            "id": str(i),
            "blocks": {
                "single": vectors.Block("dense", [v]),
                "multi": vectors.Block("dense", [v, -v]),
            },
        }
        for i in range(100)
    }
    spaces = dict.fromkeys(("single", "multi"), ("dense", 2))
    indexes = retrieval.build_indexes(docs, spaces, ivf_min_docs=32)
    ivf = indexes["single"].ivf
    assert indexes["multi"].ivf is None
    assert np.all(ivf.list_indptr[1:] == len(docs))
    np.testing.assert_array_equal(ivf.pos_to_doc_row, np.arange(len(docs)))
    np.testing.assert_array_equal(ivf.centroids, np.tile(v, (32, 1)))


def test_reorder_reuses_vector_storage_and_rebuilds_deterministically():
    rng = np.random.default_rng(13)
    size = retrieval.SpaceSize("dense", 7, 512, 512, 512)

    def build():
        index = size.allocate(512, "float16", None)
        assert isinstance(index, retrieval.DenseIndex)
        matrix = index.matrix
        matrix[:] = rows
        result = retrieval.IndexBuilder(index, pos=512, part=512).finish(
            ivf_min_docs=256
        )
        assert matrix is result.matrix
        return result.ivf

    rows = vectors.unit(rng.normal(size=(512, 7)))
    first, second = build(), build()
    np.testing.assert_array_equal(first.centroids, second.centroids)
    np.testing.assert_array_equal(first.pos_to_doc_row, second.pos_to_doc_row)
