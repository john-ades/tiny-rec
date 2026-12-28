"""Carried delta data must retain its original centers, offsets, and precision."""

import json
from dataclasses import fields

import numpy as np
import pytest

from tiny_rec import retrieval, vectors


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_carry_over_changes_part_layout_without_requantizing(dtype):
    rng = np.random.default_rng(275)

    def doc(i, parts=1):
        return {
            "id": str(i),
            "blocks": {
                "d": vectors.Block(
                    "dense", list(vectors.unit(rng.normal(size=(parts, 9))))
                ),
                "m": vectors.Block(
                    "multivector",
                    [vectors.unit(rng.normal(size=(k + 2, 5))) for k in range(parts)],
                ),
                "s": vectors.Block(
                    "sparse",
                    [{2: 0.25, 2**40 + i: -1.0 / (k + 1)} for k in range(parts)],
                ),
            },
        }

    spaces = {"d": ("dense", 9), "m": ("multivector", 5), "s": ("sparse", 0)}
    docs = {i: doc(i) for i in range(5)}
    previous = retrieval.build_indexes(docs, spaces, vector_dtype=dtype)
    # First introduce multi-part centers and gaps, then remove them again.
    for row, count in ((1, 3), (3, 2), (1, 1), (3, 1)):
        docs[row] = doc(row, count)
        reference = retrieval.build_indexes(docs, spaces, vector_dtype=dtype)
        for name, (kind, width) in spaces.items():
            src = previous[name]
            size = retrieval.SpaceSize(kind, width)
            keep = np.delete(np.arange(len(docs), dtype=np.int32), row)
            size.count_from(src, keep)
            blob, layout = vectors.encode({name: docs[row]["blocks"][name]})
            rows = next(vectors.buffer_rows(blob, layout))[2]
            size.count(json.loads(layout)[0][3])
            builder = retrieval.IndexBuilder(size.allocate(5, dtype, src.ids))
            builder.copy_from(src, keep[:row], keep[:row])
            builder.append(row, rows)
            builder.copy_from(src, keep[row:], keep[row:])
            index = previous[name] = builder.finish()
            expected = reference[name]
            for field in fields(index):
                actual = getattr(index, field.name)
                if isinstance(actual, np.ndarray):
                    assert not actual.flags.writeable
                    np.testing.assert_array_equal(
                        actual, getattr(expected, field.name), strict=True
                    )
            if kind == "multivector":
                assert index.uniform_length == expected.uniform_length
            if kind == "sparse":
                for pos in docs:
                    assert index.get_center(pos) == expected.get_center(pos)
