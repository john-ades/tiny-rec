"""Eligible columnar lookups must agree with authorized document iteration."""

from contextlib import closing

from tiny_rec import engine, feed, routing, store


def test_scoped_space_and_posting_lookups(tmp_path):
    path = tmp_path / "test.sqlite"
    store.initialize(path)
    core = engine.Engine()

    def document(key, space, tags, public=True, revision=1):
        core.document(
            db,
            "app",
            key,
            revision,
            {
                "parts": [
                    {"space_id": space, "vector": [1, 2]},
                    {
                        "space_id": "terms",
                        "type": "sparse",
                        "indices": [1],
                        "values": [1],
                    },
                ],
                "metadata": {"tags": tags},
                "visibility": "public" if public else "restricted",
            },
        )

    with closing(store.connect(path)) as db:
        with db:
            for i in range(300):
                document(f"d{i:03}", "d", ["en", "en"])
            document("rare", "rare", "only")
            document("restricted", "rare", ["en"], public=False)
        base = core.catalog(db, "app")
        with db:
            document("rare", "d", ["fr"], revision=2)
            document("d002", "d", ["fr"], public=False, revision=2)
            document("d003x", "added", ["fr", "en"])
            core.document(db, "app", "d004", 2, None)
        merged = core.catalog(db, "app")
        assert merged.base is base.base
        assert merged.space_has_public == {"d", "added", "terms"}
        assert base.space_has_public == {"d", "rare", "terms"}
        for snapshot in (base, merged):
            assert snapshot.public_docs.is_public_full
            allowed = {"restricted", "d002", "d101"}
            sources = snapshot.public.with_sources(allowed)
            assert sources == set(snapshot.public) | allowed
            assert "restricted" not in snapshot.public
            for docs in (
                snapshot.public_docs,
                snapshot.public_docs[::-1],
                snapshot.public_docs[9:1:-2],
                snapshot.select(snapshot.public, {"rare", "d000", "missing"}),
                snapshot.select(allowed, set()),
                snapshot.select(set(), set()),
            ):
                plain = [dict(doc) for doc in docs]
                ids = {doc["id"]: i for i, doc in enumerate(plain)}
                requested = ["d003x", "restricted", "d004", "d002", "missing", "rare"]
                assert docs.positions(requested).tolist() == [
                    ids[k] for k in requested if k in ids
                ]
                assert docs.positions(["rare"]).tolist() == (
                    [ids["rare"]] if "rare" in ids else []
                )
                for label in ("en", "fr", "only"):
                    assert docs.tag_positions("tags", label).tolist() == [
                        i
                        for i, doc in enumerate(plain)
                        if label in doc["metadata"]["tags"]
                    ]
                expected = {s for doc in plain for s in doc["blocks"]}
                assert docs.present_spaces(snapshot.spaces) == expected
                for refs in ({}, {"d": []}, {"rare": []}, {"added": []}, {"terms": []}):
                    args = (
                        db,
                        "app",
                        "home",
                        {"dense_first": True},
                        feed.Settings(),
                        refs,
                    )
                    assert routing.resolve(
                        *args, docs, snapshot.spaces
                    ) == routing.resolve(*args, plain, snapshot.spaces)


def test_hidden_inventory_digest_matches_explicit_ids(tmp_path):
    path = tmp_path / "test.sqlite"
    store.initialize(path)
    core = engine.Engine()
    body = {"visibility": "public", "parts": [{"space_id": "d", "vector": [0, 1]}]}
    with closing(store.connect(path)) as db:
        with db:
            for key in ("a", "b", "c"):
                core.document(db, "app", key, 1, body)
        base = core.catalog(db, "app")
        with db:
            core.document(db, "app", "ab", 1, body)
        for snapshot in (base, core.catalog(db, "app")):
            for hidden in ({"a"}, {"ab", "c"}, {"absent"}):
                docs = snapshot.select(snapshot.public, hidden)
                expected = store.digest([doc["id"] for doc in docs])
                for _ in range(2):
                    assert core._filtered_digest(snapshot, docs, hidden) == expected
