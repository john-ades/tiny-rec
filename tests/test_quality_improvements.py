"""Regression-first checks for multi-interest priors, bounded profiles, slot masks, and debiased VW signals."""

from datetime import UTC, datetime

import numpy as np
import pytest

from tiny_rec import engine, feed, ranking, retrieval, signals, store, vectors


def _anisotropic(cone, direction, cone_weight=0.84):
    """Build unit vectors inside a shared positive cone (like Granite/BERT CLS spaces)."""
    orth = direction - float(direction @ cone) * cone
    orth = orth / np.linalg.norm(orth)
    v = cone_weight * cone + np.sqrt(1.0 - cone_weight**2) * orth
    return (v / np.linalg.norm(v)).tolist()


def test_anisotropic_multi_interest_and_signed_dislike_preserve_both_hobbies():
    from evals.metrics import signed_ndcg

    rng = np.random.default_rng(7)
    d = 32
    cone = np.zeros(d)
    cone[0] = 1.0
    kayak_ax = np.zeros(d)
    kayak_ax[1] = 1.0
    camp_ax = np.zeros(d)
    camp_ax[2] = 1.0
    # Marsh birds shares some outdoor direction with kayak, whereas indoor distractors oppose it.
    birds_ax = 0.52 * kayak_ax + np.sqrt(1 - 0.52**2) * np.eye(1, d, 3)[0]

    raw_docs = {
        "kayak": _anisotropic(cone, kayak_ax),
        "camp": _anisotropic(cone, camp_ax),
        "birds": _anisotropic(cone, birds_ax),
    }
    for i in range(13):
        axis = rng.normal(size=d)
        axis[0] = 0.0
        # Several indoor items happen to point away from birds_ax inside the subspace.
        if i < 5:
            axis = -0.6 * birds_ax + 0.8 * axis / np.linalg.norm(axis)
        raw_docs[f"indoor-{i}"] = _anisotropic(cone, axis)

    docs = []
    for key in sorted(raw_docs):
        row = vectors.unit([raw_docs[key]])[0]
        docs.append(
            {
                "id": key,
                "revision": 1,
                "metadata": {},
                "blocks": {"dense": vectors.Block("dense", [row])},
                "center": {"dense": row},
            }
        )
    indexes = retrieval.build_indexes({x["id"]: x for x in docs}, {"dense": ("dense", d)})
    refs = [
        (vectors.unit([_anisotropic(cone, kayak_ax + 0.04 * rng.normal(size=d))])[0], 1.0),
        (vectors.unit([_anisotropic(cone, camp_ax + 0.04 * rng.normal(size=d))])[0], 0.8),
        (vectors.unit([raw_docs["birds"]])[0], -1.0),
    ]
    sig = retrieval.score(docs, list(range(len(docs))), "dense", refs, indexes)
    by_id = {docs[i]["id"]: float(sig.score[i]) for i in range(len(docs))}
    ranked = [docs[i]["id"] for i in np.argsort(-sig.score, kind="stable")]

    assert set(ranked[:2]) == {"kayak", "camp"}, f"Expected hobbies on top, got {ranked[:5]}"
    assert by_id["birds"] < 0 and ranked[-1] == "birds"
    grades = dict.fromkeys(raw_docs, 0) | {"kayak": 3, "camp": 2, "birds": -3}
    assert signed_ndcg(ranked, grades, 5) == pytest.approx(1.0)


def test_two_timescale_profile_compresses_stale_clones_and_keeps_dislikes(tmp_path):
    path = tmp_path / "profile.sqlite"
    store.initialize(path)
    svc = engine.Engine()
    rng = np.random.default_rng(19)
    with store.connect(path) as db:
        engine.write_policy(
            db,
            "app",
            "home",
            {
                "revision": 1,
                "actions": {
                    "save": {"kind": "state", "key": "saved", "weight": 0.9},
                    "dislike": {"kind": "state", "key": "no", "weight": -1.0},
                },
            },
        )
        # 60 nearly identical old gardening items, 2 fresh photography items, 1 disliked item.
        for i in range(60):
            noise = 0.02 * rng.normal(size=16)
            vec = np.eye(1, 16, 0)[0] + noise
            svc.document(
                db,
                "app",
                f"old-{i:02d}",
                1,
                {"visibility": "public", "parts": [{"name": "t", "space_id": "s", "vector": vec.tolist()}]},
                now=10 + i,
            )
        for i in range(4):
            vec = np.eye(1, 16, 1)[0] + 0.01 * rng.normal(size=16)
            svc.document(
                db,
                "app",
                f"new-{i}",
                1,
                {"visibility": "public", "parts": [{"name": "t", "space_id": "s", "vector": vec.tolist()}]},
                now=100 + i,
            )
        svc.document(
            db,
            "app",
            "bad-0",
            1,
            {"visibility": "public", "parts": [{"name": "t", "space_id": "s", "vector": np.eye(1, 16, 2)[0].tolist()}]},
            now=50,
        )
        svc.document(
            db,
            "app",
            "bad-twin",
            1,
            {"visibility": "public", "parts": [{"name": "t", "space_id": "s", "vector": np.eye(1, 16, 2)[0].tolist()}]},
            now=51,
        )
        events = []
        for i in range(60):
            events.append(
                {
                    "event_id": f"s-old-{i}",
                    "document_id": f"old-{i:02d}",
                    "action": "save",
                    "value": True,
                    "state_revision": 1,
                    "occurred_at": datetime.fromtimestamp(1000 + i, UTC).isoformat(),
                }
            )
        events.append(
            {
                "event_id": "s-bad",
                "document_id": "bad-0",
                "action": "dislike",
                "value": True,
                "state_revision": 1,
                "occurred_at": datetime.fromtimestamp(2000, UTC).isoformat(),
            }
        )
        for i in range(2):
            events.append(
                {
                    "event_id": f"s-new-{i}",
                    "document_id": f"new-{i}",
                    "action": "save",
                    "value": True,
                    "state_revision": 1,
                    "occurred_at": datetime.fromtimestamp(100_000 + i * 10, UTC).isoformat(),
                }
            )
        engine.ingest(
            db,
            "app",
            {
                "actor": {"kind": "user", "id": "u1"},
                "surface": "home",
                "policy_revision": 1,
                "events": events,
            },
            {"events"},
            100_050,
        )
        res = svc.recommend(
            db,
            "app",
            {
                "request_id": "shift-feed",
                "actor": {"kind": "user", "id": "u1"},
                "surface": "home",
                "limit": 4,
                "eligibility": {
                    "mode": "allowlist",
                    "document_ids": ["old-59", "new-2", "new-3", "bad-twin"],
                },
            },
            100_060,
        )
        audit = db.execute("SELECT audit FROM decisions WHERE request_id='shift-feed'").fetchone()[0]
        import json

        parsed = json.loads(audit)
        # Positive reference count must be bounded instead of growing linearly with all 62 saves.
        assert parsed["retrieval"].get("reference_count", 999) <= 20
        by_id = {c["document_id"]: c["prior"] for c in parsed["candidates"]}
        assert by_id["bad-twin"] == pytest.approx(-1.0, abs=0.02)
        assert res["items"][0]["document_id"] in {"new-2", "new-3"}


def test_per_interest_shortlist_and_slot_masks_prevent_starvation_and_rank0_discovery():
    d = 32
    docs = []
    # 70 items matching Interest A across 6 distinct sub-clusters so global top-5 leaders are all A.
    for i in range(70):
        v = np.zeros(d)
        v[0] = 0.90
        v[2 + (i % 6)] = np.sqrt(1 - 0.90**2)
        row = vectors.unit([v])[0]
        docs.append(
            {
                "id": f"a-{i:02d}",
                "revision": 1,
                "metadata": {"cluster": f"a-sub-{i % 6}"},
                "blocks": {"s": vectors.Block("dense", [row])},
                "center": {"s": row},
            }
        )
    # 2 items matching Secondary Interest B (weight 0.70 < 0.90 so raw score < all 70 A items).
    for i in range(2):
        v = np.zeros(d)
        v[1] = 1.0
        row = vectors.unit([v])[0]
        docs.append(
            {
                "id": f"b-{i}",
                "revision": 1,
                "metadata": {"cluster": f"b-sub-{i}"},
                "blocks": {"s": vectors.Block("dense", [row])},
                "center": {"s": row},
            }
        )
    # 10 unrelated items.
    for i in range(10):
        v = np.eye(1, d, 10 + i)[0]
        docs.append(
            {
                "id": f"u-{i}",
                "revision": 1,
                "metadata": {"cluster": f"u-{i}"},
                "blocks": {"s": vectors.Block("dense", [v])},
                "center": {"s": v},
            }
        )
    q_a = np.eye(1, d, 0)[0]
    q_b = np.eye(1, d, 1)[0]
    options = feed.Settings()
    groups = feed.clusters(docs, options)
    interests_meta = {"int_a": (1.0, {"s": q_a}), "int_b": (0.70, {"s": q_b})}
    selection = feed.Selection(groups, options, interests_meta)
    _, audit = ranking.rank(
        docs, {"s": [(q_a, 1.0), (q_b, 0.70)]}, [], {}, {}, 5, 11, decision=selection
    )
    pool_ids = {c["document_id"] for c in audit["candidates"]}
    assert any(k.startswith("b-") for k in pool_ids), "Secondary interest starved out of 64-item shortlist"

    # Also verify an exact-SKU-style query below 0.80 cosine does not turn Slot 0 into a discovery draw.
    q_sku = vectors.unit([[0.77, np.sqrt(1 - 0.77**2)] + [0.0] * (d - 2)])[0]
    sku_docs = [
        {
            "id": "exact-sku",
            "revision": 1,
            "metadata": {},
            "blocks": {"s": vectors.Block("dense", [np.eye(1, d, 0)[0]])},
            "center": {"s": np.eye(1, d, 0)[0]},
        },
        *[
            {
                "id": f"dist-{i}",
                "revision": 1,
                "metadata": {},
                "blocks": {"s": vectors.Block("dense", [np.eye(1, d, 3 + i)[0]])},
                "center": {"s": np.eye(1, d, 3 + i)[0]},
            }
            for i in range(15)
        ],
    ]
    sel_sku = feed.Selection(
        feed.clusters(sku_docs, options), options, {"q": (1.0, {"s": q_sku})}
    )
    _, sku_audit = ranking.rank(
        sku_docs, {"s": [(q_sku, 1.0)]}, [], {}, {}, 5, 3, decision=sel_sku
    )
    assert sku_audit["slots"][0]["intent"] != "discovery"
    assert sku_audit["slots"][0]["document_id"] == "exact-sku"


def test_residual_pal_signals_debias_position_and_stabilize_order(tmp_path):
    """Strong item buried at slot 3 must beat mediocre item boosted by slot-0 position bias."""
    rng = np.random.default_rng(23)
    exam = [0.92, 0.50, 0.28, 0.14]  # Steep top-slot examination decay
    records = []
    for turn in range(60):
        actor = f"user:{turn % 15}"
        # True item conversion given examination: item 'deep_gem' = 0.85, 'top_mediocre' = 0.35, fillers = 0.15
        # Logging policy almost always puts 'top_mediocre' at slot 0 and 'deep_gem' at slot 3 (90% of time).
        if turn % 10 == 0:
            order = ["deep_gem", "f1", "f2", "top_mediocre"]
        else:
            order = ["top_mediocre", "f1", "f2", "deep_gem"]
        specs = {
            "top_mediocre": (0.75, 0.10, 0.35),
            "deep_gem": (0.25, 0.85, 0.85),
            "f1": (0.40, 0.20, 0.15),
            "f2": (0.30, 0.25, 0.15),
        }
        candidates = []
        for doc_id in ("top_mediocre", "deep_gem", "f1", "f2"):
            s_a, s_b, _ = specs[doc_id]
            candidates.append(
                {
                    "document_id": doc_id,
                    "prior": 0.5 * (s_a + s_b),
                    "signals": {
                        "fast_a": {"kind": "dense", "similarity": s_a, "positive": s_a, "negative": 0.0},
                        "deep_b": {"kind": "sparse", "similarity": s_b, "positive": s_b, "negative": 0.0},
                    },
                }
            )
        idx_map = {c["document_id"]: idx for idx, c in enumerate(candidates)}
        slots, rewards = [], []
        for pos, doc_id in enumerate(order):
            p_true = specs[doc_id][2]
            clicked = int(rng.random() < exam[pos] * p_true)
            slots.append({"action_index": idx_map[doc_id], "document_id": doc_id})
            rewards.append(float(clicked))
        records.append(
            {
                "actor": actor,
                "audit": {"shared": [], "candidates": candidates, "slots": slots},
                "rewards": rewards,
            }
        )

    rows, _ = signals.examples(records, training=False)
    spaces = signals.support(rows)
    by_id = {r.candidate["document_id"]: r.candidate for r in rows}
    with signals.fit(rows, spaces) as ws:
        p_med = signals.predict(ws, "user:new", [], by_id["top_mediocre"], spaces)
        p_gem = signals.predict(ws, "user:new", [], by_id["deep_gem"], spaces)
    assert p_gem > p_med, f"Position bias inverted item quality: deep_gem={p_gem:.3f} <= top_mediocre={p_med:.3f}"


def test_legacy_serializer_v1_compatibility_and_wrong_prior_bandit_recovery():
    from vowpalwabbit import Workspace

    card_a = {
        "document_id": "a",
        "prior": 0.5,
        "signals": {"img": {"kind": "dense", "similarity": 0.9, "positive": 0.9, "negative": 0.0}},
    }
    card_b = {
        "document_id": "b",
        "prior": 0.5,
        "signals": {"img": {"kind": "dense", "similarity": 0.1, "positive": 0.1, "negative": 0.0}},
    }
    spaces = {"img": 10}
    ws = Workspace("--quiet --loss_function logistic --link logistic -b 20 -q sr --random_seed 17")
    try:
        for _ in range(15):
            ws.learn(f"1 {signals.features('u', [], card_a, spaces, serializer=1)}")
            ws.learn(f"-1 {signals.features('u', [], card_b, spaces, serializer=1)}")
        legacy_spec = {
            "schema": "signals-v1",
            "personal": False,
            "weight": 1.0,
            "base_rate": 0.5,
            "spaces": spaces,
        }
        pool = [dict(card_a), dict(card_b)]
        utilities = signals.score_pool(ws, legacy_spec, "u", [], pool)
        assert utilities[0] > 0 > utilities[1]
        assert pool[0]["objective_probability"] == pytest.approx(
            signals.predict(ws, "u", [], card_a, spaces, serializer=1)
        )
        assert pool[1]["objective_probability"] == pytest.approx(
            signals.predict(ws, "u", [], card_b, spaces, serializer=1)
        )
    finally:
        ws.finish()

    # Wrong-prior 2-action bandit recovery probe: exploration must still allow CCB to flip a wrong prior.
    docs = [
        {"id": "wrong_top", "revision": 1, "metadata": {"tag": "wrong"}, "vectors": [[1.0, 0.0]]},
        {"id": "true_winner", "revision": 1, "metadata": {"tag": "right"}, "vectors": [[0.4, 0.9165]]},
    ]
    records = []
    for i in range(80):
        items, audit = ranking.rank(docs, [(np.array([1.0, 0.0]), 1.0)], [], {}, {}, 1, 500 + i)
        chosen = items[0]["document_id"]
        records.append(
            {
                "actor": f"u{i % 16}",
                "audit": audit,
                "rewards": [1.0 if chosen == "true_winner" else 0.0],
            }
        )
    blob = ranking.train_policy(records)
    assert blob is not None
    wins = sum(
        ranking.rank(docs, [(np.array([1.0, 0.0]), 1.0)], [], {}, {}, 1, 900 + i, model=blob)[0][0]["document_id"]
        == "true_winner"
        for i in range(40)
    )
    assert wins >= 30, f"CCB failed to recover from wrong prior: {wins}/40"

