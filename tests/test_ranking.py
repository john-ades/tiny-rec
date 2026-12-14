"""Content ranking, conditional choice probabilities and the pinned encoder."""

import json
import math

import numpy as np
import pytest

from tiny_rec.ranking import (
    rank,
)


def doc(key, vector, **metadata):
    return {"id": key, "revision": 2, "metadata": metadata, "vectors": [vector]}


def test_onboarding_context_and_conditional_replay():
    docs = [
        doc("garden", [1, 0]),
        doc("soil", [0.99, 0.01]),
        doc("city", [0, 1], edition="am"),
    ]

    def priors(preferences, context):
        _, audit = rank(
            docs,
            [],
            preferences,
            context,
            {"daypart": {"document_field": "edition", "boost": 1}},
            3,
            1,
        )
        return {item["document_id"]: item["prior"] for item in audit["candidates"]}

    garden = priors(["garden"], {})
    assert garden["garden"] >= garden["soil"] > garden["city"]
    city = priors(["city"], {})
    assert city["city"] > city["soil"]
    assert priors([], {"daypart": "am"}) == {"garden": 0, "soil": 0, "city": 1}
    items, audit = rank(docs, [], ["garden"], {}, {}, 5, 1)
    assert (items, audit) == rank(docs[::-1], [], ["garden"], {}, {}, 5, 1)
    assert len({x["document_id"] for x in items}) == len(items) == 3
    assert all(0 < s["probability"] <= 1 for s in audit["slots"])
    assert audit["slots"][-1]["probability"] == pytest.approx(1)
    json.dumps(audit, allow_nan=False)


def test_content_probabilities_include_the_winner_in_the_random_draw():
    docs = [doc("match", [1, 0]), doc("other", [0, 1])]
    probabilities = {}
    for seed in range(100):
        _, audit = rank(docs, [(np.array([1, 0]), 1)], [], {}, {}, 2, seed)
        first, last = audit["slots"]
        assert first["support"] == "0x3" and last["probability"] == 1
        probabilities[first["document_id"]] = first["probability"]
    assert probabilities == pytest.approx({"match": 0.85 + 0.15 / 2, "other": 0.15 / 2})


def test_no_seed_shortlist_is_bounded_and_covers_distinct_directions():
    rows = [doc(str(i), [1, 0]) for i in range(135)] + [doc("rare", [0, 1])]
    items, audit = rank(rows, [], [], {}, {}, 5, 18)
    assert len(audit["candidates"]) == 64
    assert any(c["document_id"] == "rare" for c in audit["candidates"][:2])
    assert len(items) == 5
    assert rank([], [], [], {}, {}, 5, 18)[0] == []


def test_cached_real_granite_cls_space():
    try_to_load_from_cache = pytest.importorskip(
        "huggingface_hub"
    ).try_to_load_from_cache

    from examples.granite_embeddings import GRANITE, REVISION, GraniteEncoder

    if not isinstance(
        try_to_load_from_cache(GRANITE, "onnx/model.onnx", revision=REVISION), str
    ):
        pytest.skip(
            "Download the pinned Granite ONNX checkpoint to run real-encoder coverage"
        )
    encoder = GraniteEncoder()
    vectors = encoder.encode(
        [
            "How to grow vegetables",
            "Tomato plants in a vegetable garden",
            "Investigating software build errors",
        ]
    )
    assert vectors.shape == (3, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), np.ones(3), atol=1e-5)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
    assert math.isfinite(float(vectors.min()))
