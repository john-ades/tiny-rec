"""Sharing public inventories must respect scopes, transactions and eviction."""

from contextlib import closing

import numpy as np
import pytest

from tiny_rec import engine, feed, store, vectors


def _doc(group, public=True):
    return {
        "visibility": "public" if public else "restricted",
        "metadata": {"cluster": group},
        "parts": [{"space_id": "d", "vector": [1, 0]}],
    }


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "catalog.sqlite"
    store.initialize(path)
    core = engine.Engine()
    with closing(store.connect(path)) as db:
        with db:
            engine.write_policy(db, "app", "home", {"revision": 1, "actions": {}})
            for i in range(150):
                core.document(db, "app", f"d{i:03}", 1, _doc(str(i // 3)))
            core.document(db, "app", "private", 1, _doc("secret", False))
        core.catalog(db, "app")
        with db:
            core.document(db, "app", "d010", 2, _doc("replaced"))
            core.document(db, "app", "d011", 2, None)
            core.document(db, "app", "d011a", 1, _doc("extra"))
        snapshot = core.catalog(db, "app")
        assert snapshot.delta is not None
        yield db, core, snapshot


def _draw(db, core, actor, request_id, allowed=None):
    eligibility = (
        {"mode": "public"}
        if allowed is None
        else {"mode": "allowlist", "document_ids": allowed}
    )
    core.recommend(
        db,
        "app",
        {
            "request_id": request_id,
            "actor": {"kind": "user", "id": actor},
            "surface": "home",
            "limit": 3,
            "eligibility": eligibility,
        },
        1000,
    )
    row = db.execute(
        "SELECT audit FROM decisions WHERE request_id=?", (request_id,)
    ).fetchone()
    return store.loads(row[0])["feed"]["inventory"]


def _hide(db, actor, keys):
    db.executemany(
        "INSERT INTO states VALUES ('app',?,?,'hide',1,1,0,1)",
        (("user:" + actor, key) for key in keys),
    )


def test_distinct_exclusions_share_one_pinned_base(catalog, monkeypatch):
    db, core, snap = catalog
    with db:
        base_key = _draw(db, core, "default", "base")
        base = core.base_groups[base_key]

        def unexpected(*args):
            pytest.fail("a tagged exclusion must not rebuild the inventory")

        monkeypatch.setattr(feed, "clusters", unexpected)
        for actor, hidden in enumerate(sorted(snap.public)[:100]):
            name = str(actor)
            _hide(db, name, [hidden])
            key = _draw(db, core, name, name)
            view = core.groups[key]
            assert isinstance(view, feed.DeltaGroupMap)
            assert view._base is base and hidden not in view
        assert list(core.base_groups) == [base_key]
        assert len(core.groups) == 32
        assert _draw(db, core, "default", "again") == base_key
        assert db.execute("SELECT count(*) FROM feed_inventories").fetchone()[0] == 101


def test_public_intersection_boundary_and_restart(catalog):
    db, core, snap = catalog
    ids = sorted(snap.public)
    hidden = ids[:12] + ids[-3:]
    with db:
        _hide(db, "private", ["private", "gone"])
        base = _draw(db, core, "private", "base")
        _hide(db, "small", [*hidden, "private", "gone"])
        delta = _draw(db, core, "small", "delta")
        assert delta == store.digest(["delta-v1", base, hidden])
        _hide(db, "large", hidden + [ids[40]])
        large = _draw(db, core, "large", "large")
        allowed = _draw(db, core, "default", "allow", ids[1:] + ["private"])
        for key in (allowed, large):
            row = db.execute(
                "SELECT payload FROM feed_inventories WHERE id=?", (key,)
            ).fetchone()
            assert isinstance(store.loads(row[0]), list)
        assert "private" in feed.load_inventory(db, "app", allowed)
        assert "private" not in feed.load_inventory(db, "app", base)

    # A restart collapses the live base and delta segments into one segment.
    fresh = engine.Engine()
    with db:
        assert _draw(db, fresh, "small", "restart") == delta
    for cache in (core.groups, fresh.groups):
        view = cache[delta]
        expected = feed.load_inventory(db, "app", delta)
        assert list(view) == list(expected)
        assert view.cluster_count == len({g for _, g, _ in expected.values()})
        order = np.random.default_rng(73).permutation(len(view))
        codes = [view.vocab[g] for _, g, _ in expected.values()]
        np.testing.assert_array_equal(view.codes_for(order), np.asarray(codes)[order])


def test_rolled_back_inventory_and_reused_generation(catalog):
    db, core, _ = catalog
    with db:
        _hide(db, "user", ["d001"])
    db.execute("BEGIN")
    first = _draw(db, core, "user", "trial")
    assert first in core.groups
    db.rollback()
    assert not db.execute("SELECT 1 FROM feed_inventories").fetchone()
    with db:
        assert _draw(db, core, "user", "retry") == first
        assert "d001" not in feed.load_inventory(db, "app", first)
    db.execute("SAVEPOINT change")
    core.document(db, "app", "d000", 2, _doc("discarded"))
    provisional = _draw(db, core, "user", "change")
    assert provisional not in core.groups
    db.execute("ROLLBACK TO change")
    db.execute("RELEASE change")
    with db:
        core.document(db, "app", "d000", 2, _doc("kept"))
    with db:
        assert _draw(db, core, "user", "kept") == provisional
        assert feed.load_inventory(db, "app", provisional)["d000"][1] == "tag:kept"


def test_public_lru_does_not_retain_old_bases_via_deltas(catalog):
    db, core, _ = catalog
    with db:
        _hide(db, "user", ["d001"])
    for i in range(11):
        with db:
            core.document(db, "app", "d000", i + 2, _doc(str(i)))
        with db:
            _draw(db, core, "user", str(i))
    assert len(core.base_groups) == 8
    assert len(core.groups) == 8
    assert all(
        any(view._base is base for base in core.base_groups.values())
        for view in core.groups.values()
    )


@pytest.mark.parametrize("hybrid", [False, True])
def test_exclusion_can_change_a_borderline_cosine_without_dropping_followers(
    tmp_path, hybrid
):
    path = tmp_path / "boundary.sqlite"
    store.initialize(path)
    core = engine.Engine(vector_dtype="float32" if hybrid else "float16")
    if hybrid:
        # Hiding the only two-space follower switches the other rows from
        # weighted float64 comparison to single-space float32 comparison.
        rows = [[1.0, 0.0] for _ in range(10)]
        rows[2] = [0.9, np.sqrt(0.19)]
        hidden = {"01"}
        options = feed.Settings()
    else:
        # Removing a singleton changes the bank length. Some BLAS backends
        # then use a different reduction for the last document's cosine.
        bank = vectors.unit(np.random.default_rng(5).normal(size=(64, 64)))
        query = vectors.unit([2 * bank[3] + bank[5]])[0]
        rows = [*bank.tolist(), query.tolist()]
        hidden = {"00"}
        options = feed.Settings(similarity=0.8993575572967529)

    with closing(store.connect(path)) as db:
        with db:
            for i, row in enumerate(rows):
                parts = [{"space_id": "d", "vector": row}]
                if hybrid and i == 1:
                    parts.append({"space_id": "x", "vector": [0, 1]})
                core.document(
                    db, "app", f"{i:02}", 1, {"visibility": "public", "parts": parts}
                )
        for process in [core, engine.Engine(vector_dtype=core.vector_dtype)]:
            snap = process.catalog(db, "app")
            docs = snap.select(snap.public, hidden)
            with db:
                key, groups = process._inventory(
                    db, "app", snap, docs, options, True, hidden
                )
                expected = feed.clusters(docs, options)
                assert groups == expected
                assert {
                    i: g for i, (_, g, _) in feed.load_inventory(db, "app", key).items()
                } == expected
                # Keep only the list snapshot so the second pass tests a cold
                # base load followed by creation of the same exclusion.
                db.execute("DELETE FROM feed_inventories WHERE id=?", (key,))
