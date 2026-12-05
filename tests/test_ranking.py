"""VW executes in tests. Cached pinned weights enable the real-encoder test."""

import json
import math

import numpy as np
import pytest

from tiny_rec.ranking import (
    GraniteEncoder,
    _load,
    _logged_slate_weight,
    rank,
    validated_vw_update,
)


def doc(key, vector, **metadata):
    return {"id": key, "revision": 2, "metadata": metadata, "vectors": [vector]}


def test_vw_onboarding_context_and_conditional_replay():
    docs = [
        doc("garden", [1, 0]),
        doc("soil", [0.99, 0.01]),
        doc("city", [0, 1], edition="am"),
    ]

    def first(preferences, ctx, i):
        return rank(
            docs,
            [],
            preferences,
            ctx,
            {"daypart": {"document_field": "edition", "boost": 1}},
            3,
            i,
        )[0][0]["document_id"]

    assert sum(first(["garden"], {}, i) in ("garden", "soil") for i in range(100)) > 75
    assert sum(first(["city"], {}, i) == "city" for i in range(100)) > 75
    assert sum(first([], {"daypart": "am"}, i) == "city" for i in range(100)) > 75
    ws = _load(None)
    try:
        for i in range(10):
            a = rank(docs, [], ["garden"], {}, {}, 5, i)
            b = rank(docs[::-1], [], ["garden"], {}, {}, 5, i)
            assert a == b
            items, audit = a
            assert len({x["document_id"] for x in items}) == len(items) == 3
            assert all(0 < s["probability"] <= 1 for s in audit["slots"])
            assert audit["slots"][-1]["probability"] == pytest.approx(1)
            assert _logged_slate_weight(ws, {"audit": audit}) == pytest.approx(
                0, abs=1e-5
            )
            json.dumps(audit, allow_nan=False)
    finally:
        ws.finish()


def test_no_seed_shortlist_is_bounded_and_covers_distinct_directions():
    rows = [doc(str(i), [1, 0]) for i in range(135)] + [doc("rare", [0, 1])]
    items, audit = rank(rows, [], [], {}, {}, 5, 18)
    assert len(audit["candidates"]) == 64
    assert any(c["document_id"] == "rare" for c in audit["candidates"][:2])
    assert len(items) == 5
    assert rank([], [], [], {}, {}, 5, 18)[0] == []


def test_vw_fit_gate_rejects_sparse_actor_and_unobserved_rewards():
    assert validated_vw_update([])[1]["status"] == "insufficient_data"
    _, audit = rank(
        [doc("a", [1, 0]), doc("b", [0, 1])], [], ["a"], {}, {}, 2, "sample"
    )
    rows = [
        {
            "actor": "a",
            "audit": audit,
            "rewards": [None, 1],
            "decided_at": i,
            "matured_at": i + 5,
        }
        for i in range(45)
    ]
    assert validated_vw_update(rows)[0] is None


def test_vw_fits_offline_and_exports_only_a_validated_policy():
    docs = [doc("a", [1, 0], topic="alpha"), doc("b", [0, 1], topic="beta")]
    _, template = rank(docs, [], ["a"], {}, {}, 1, "s")
    rows = []
    rng = np.random.default_rng(83)
    for i in range(500):
        # Uniform logged policy, separate from either evaluated policy.
        action = int(rng.integers(2))
        chosen = template["candidates"][action]["document_id"]
        audit = dict(
            template,
            slots=[{"action_index": action, "document_id": chosen, "probability": 0.5}],
        )
        rows.append(
            {
                "actor": str(i % 30),
                "audit": audit,
                "rewards": [int(chosen == "b")],
                "decided_at": i,
                "matured_at": i + 1,
            }
        )
    model, report = validated_vw_update(rows)
    assert report["status"] == "promoted", report
    assert isinstance(model, bytes)
    result = [
        rank(docs, [], ["a"], {}, {}, 1, i, model)[0][0]["document_id"]
        for i in range(50)
    ]
    assert result.count("b") > 36
    for r in rows:
        r["rewards"] = [0]
    assert validated_vw_update(rows)[0] is None


def test_cached_real_granite_cls_space():
    from huggingface_hub import try_to_load_from_cache

    from tiny_rec.ranking import GRANITE, REVISION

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
