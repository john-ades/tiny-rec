"""Graph discovery through public catalog, profile, recommendation and VW APIs."""

from contextlib import closing
from datetime import UTC, datetime
from math import sqrt

import pytest

from tiny_rec import adaptive, engine, rollout, store
from tiny_rec.api import validator

SCOPE = ("app", "home", 1)
ACTOR = {"kind": "user", "id": "viewer"}
GRAPH = {"type": "graph", "space_id": "g", "edges": [], "name": "links"}
DENSE = {"space_id": "d", "vector": [1, 0], "name": "title"}


@pytest.fixture
def graph(tmp_path):
    path = tmp_path / "graph.db"
    store.initialize(path)
    with closing(store.connect(path)) as db:
        with db:
            engine.write_policy(
                db,
                *SCOPE[:2],
                {
                    "revision": 1,
                    "feed": {"dense_first": False, "exploration": 0},
                    "actions": {
                        "like": {"kind": "state", "key": "taste", "weight": 1},
                        "dislike": {"kind": "state", "key": "taste", "weight": -1},
                    },
                },
            )
        yield engine.Engine(vector_dtype="float32"), db


def publish(graph, key, *parts, kind="movie", revision=1):
    core, db = graph
    body = {
        "revision": revision,
        "visibility": "public",
        "parts": list(parts) or [GRAPH],
        "metadata": {"kind": kind},
    }
    core.document(db, "app", key, revision, body, 1)


def link(source, *targets, **fields):
    return dict(source_id=source, targets=list(targets), revision=1, **fields)


def connect(graph, *edges, space="g"):
    core, db = graph
    core.edges(db, "app", {"space_id": space, "edges": list(edges)})


def preferences(graph, likes, dislikes=()):
    _, db = graph
    events = [
        {
            "action": action,
            "event_id": doc,
            "document_id": doc,
            "value": True,
            "state_revision": 1,
            "occurred_at": datetime.fromtimestamp(10, UTC).isoformat(),
        }
        for action, docs in (("like", likes), ("dislike", dislikes))
        for doc in docs
    ]
    batch = {"actor": ACTOR, "surface": "home", "policy_revision": 1, "events": events}
    results = engine.ingest(db, "app", batch, {"events"}, 10)["results"]
    assert all(r["status"] == "accepted" for r in results)


def audit(graph, key):
    _, db = graph
    return store.loads(
        db.execute("SELECT audit FROM decisions WHERE request_id=?", (key,)).fetchone()[
            0
        ]
    )


def draw(graph, key, *seeds, kind=None, **options):
    core, db = graph
    scope = {"mode": "public"}
    if kind:
        scope["tags"] = {"kind": kind}
    body = {
        "request_id": key,
        "actor": ACTOR,
        "surface": "home",
        "limit": 10,
        "eligibility": scope,
        "seed_document_ids": list(seeds),
        **options,
    }
    with db:
        response = core.recommend(db, "app", body, 100)
    validator("RecommendResponse").validate(response)
    return (
        {r["document_id"]: r for r in response["items"]},
        {r["document_id"]: r for r in audit(graph, key)["candidates"]},
    )


def test_latent_bridge_promotion_withdrawal_and_prearrival_tombstone(graph):
    core, db = graph
    actor = "actor:unpublished"
    with db:
        for movie in ("m1", "m2"):
            publish(graph, movie)
        connect(graph, link("m1", actor), link("m2", actor))
    items, cards = draw(graph, "latent", "m1")
    assert set(items) == {"m1", "m2"}
    assert items["m2"]["via_document_id"] == actor
    assert cards["m2"]["prior"] > 0
    _, cards = draw(graph, "latent-seed", actor)
    assert all(cards[m]["prior"] > 0 for m in ("m1", "m2"))
    assert audit(graph, "latent-seed")["feed"]["seeded"]

    with db:
        publish(graph, actor, kind="actor")
    items, _ = draw(graph, "promoted", "m1", kind="actor")
    assert list(items) == [actor]
    assert items[actor]["via_document_id"] == "m1"
    with db:
        core.document(db, "app", actor, 2, None)
    items, cards = draw(graph, "withdrawn", "m1")
    assert actor not in items and "via_document_id" not in items["m2"]
    assert cards["m2"]["prior"] == 0

    with db:
        core.document(db, "app", "banned", 1, None)
        connect(graph, link("m1", "banned"), link("m2", "banned"))
    _, cards = draw(graph, "banned", "m1", actor, "banned")
    assert all(c["prior"] == 0 for c in cards.values())
    with db:
        publish(graph, actor, kind="actor", revision=3)
    items, _ = draw(graph, "restored", "m1", kind="movie")
    assert items["m2"]["via_document_id"] == actor


def test_likes_retrieve_orthogonal_movies_through_shared_cast(graph):
    _, db = graph
    with db:
        for i in range(4):
            publish(graph, f"m{i}", dict(DENSE, vector=[int(i == j) for j in range(4)]))
        connect(graph, link("actor:collette", "m1", "m2", "m3"))
        preferences(graph, ["m1", "m2"])
    items, cards = draw(graph, "cast")
    assert next(iter(items)) == "m3"
    assert cards["m3"]["signals"]["d"]["positive"] == 0
    assert cards["m3"]["prior"] > cards["m0"]["prior"] == 0
    for entry in (items["m3"], cards["m3"], cards["m3"]["signals"]["g"]):
        assert entry["via_document_id"] == "actor:collette"
    assert "via_document_id" not in items["m0"]


def test_weighted_bridge_attribution_and_unselected_candidates(graph):
    _, db = graph
    with db:
        for movie in ("a", "b"):
            publish(graph, movie)
        for name in ("cast", "crew"):
            connect(
                graph,
                link("start", name, reverse_weight=0),
                link(name, "a", "b", reverse_weight=0),
                space=name,
            )
        engine.write_policy(
            db,
            "app",
            "home",
            {
                "revision": 2,
                "actions": {},
                "feed": {"space_weights": {"cast": 1, "crew": 3}},
            },
        )
    items, cards = draw(graph, "weighted", "start", limit=1)
    assert len(items) == 1 and len(cards) == 2
    assert next(iter(items.values()))["via_document_id"] == "crew"
    for candidate in cards.values():
        assert candidate["via_document_id"] == "crew"
        assert candidate["signals"]["cast"]["via_document_id"] == "cast"
        assert candidate["signals"]["crew"]["via_document_id"] == "crew"


def test_pure_graph_centers_drive_inferred_groups(graph):
    _, db = graph
    with db:
        for movie in ("a", "b", "c"):
            publish(graph, movie)
        # Each center has a unit self-anchor and a shared coordinate of
        # 40/sqrt(80), giving the pair cosine 20/21 > 0.9.
        connect(
            graph,
            link("a", "shared", weight=40, reverse_weight=0),
            link("b", "shared", weight=40, reverse_weight=0),
        )
    _, cards = draw(graph, "clusters")
    assert cards["a"]["cluster"] == cards["b"]["cluster"] != cards["c"]["cluster"]
    assert audit(graph, "clusters")["feed"]["eligible_clusters"] == 2


def test_ten_seeds_three_hops_and_deterministic_bridge_tie(graph):
    _, db = graph
    movies = [f"movie:{i}" for i in range(10)]
    with db:
        for i, movie in enumerate(movies):
            # Both sides send the same mass to the intermediate movie.
            tag = "tag:b" if i < 5 else "tag:a"
            publish(
                graph, movie, dict(GRAPH, edges=[{"relation": "tag", "target_id": tag}])
            )
        publish(graph, "tag:emergent", kind="tag")
        publish(graph, "tag:unrelated", kind="tag")
        connect(
            graph,
            link("tag:b", "movie:bridge", reverse_weight=0),
            link("tag:a", "movie:bridge", reverse_weight=0),
            link("movie:bridge", "tag:emergent", reverse_weight=0),
        )
    items, cards = draw(graph, "emergent", *movies, kind="tag")
    assert list(items) == ["tag:emergent", "tag:unrelated"]
    assert items["tag:emergent"]["via_document_id"] == "tag:a"
    assert cards["tag:emergent"]["prior"] > cards["tag:unrelated"]["prior"] == 0


def test_four_hop_hierarchy_halts_at_weighted_hub_but_scores_it(graph):
    _, db = graph
    tracks = [f"track:{i}" for i in range(1, 501)]
    with db:
        for track in tracks:
            publish(graph, track, kind="seed" if track == "track:1" else "track")
        publish(graph, "genre:rock", kind="genre")
        # r(hub) / w_out = 0.35 / 5000, below the push threshold.
        connect(
            graph,
            link("genre:rock", *tracks, weight=10, reverse_weight=1),
            link("track:1", "album:1", reverse_weight=0),
            link("album:1", "artist:miles", reverse_weight=0),
            link("artist:miles", "album:2", reverse_weight=0),
            link("album:2", "track:2", reverse_weight=0),
        )
    items, cards = draw(graph, "tracks", "track:1", kind="track")
    assert next(iter(items)) == "track:2"
    assert items["track:2"]["via_document_id"] == "album:1"
    assert cards["track:2"]["signals"]["g"]["raw"] == pytest.approx(
        0.30 * 0.70**4 / 2 / 11**0.35
    )
    assert all(c["prior"] == 0 for k, c in cards.items() if k != "track:2")
    items, cards = draw(graph, "genres", "track:1", kind="genre")
    # The hub receives a direct contribution and a later push from track:2.
    # A valid multi-hop bridge takes precedence over a direct seed.
    assert items["genre:rock"]["via_document_id"] == "album:1"
    assert cards["genre:rock"]["prior"] > 0


def test_directed_social_links_do_not_recommend_reverse_followers(graph):
    _, db = graph
    spam = [f"bot:{i}" for i in range(50)]
    with db:
        for key in ["alice", "carol", "post:a", "post:c", *spam]:
            publish(graph, key)
        for bot in spam:
            publish(graph, f"post:{bot}")
        connect(
            graph,
            link("alice", "post:a", "carol", reverse_weight=0),
            link("carol", "post:c", reverse_weight=0),
            *(link(bot, "alice", f"post:{bot}", reverse_weight=0) for bot in spam),
        )
        preferences(graph, ["alice"])
    items, cards = draw(graph, "social", limit=104)
    assert items["post:a"]["via_document_id"] == "alice"
    assert items["post:c"]["via_document_id"] == "carol"
    # No hop-zero self-boost or reverse walk into the followers.
    assert len(cards) == 104
    assert {k for k, c in cards.items() if c["prior"] > 0} == {
        "post:a",
        "post:c",
        "carol",
    }


def test_signed_channels_protect_shared_genre_from_single_dislike(graph):
    _, db = graph
    likes = ["m1", "m2", "m3"]
    with db:
        for key in [*likes, "m4", "scifi", "good", "actor:bad", "bad2"]:
            publish(graph, key)
        connect(
            graph,
            *(link(movie, "scifi", reverse_weight=0) for movie in likes),
            link("m4", "scifi", "actor:bad", reverse_weight=0),
            link("scifi", "good", reverse_weight=0),
            link("actor:bad", "bad2", reverse_weight=0),
        )
        preferences(graph, likes, ["m4"])
    items, cards = draw(graph, "dislikes")
    assert cards["scifi"]["prior"] > 0 and cards["good"]["prior"] > 0
    assert items["good"]["via_document_id"] == "scifi"
    for key in ("actor:bad", "bad2"):
        assert cards[key]["prior"] < 0 and "via_document_id" not in items[key]


def test_ephemeral_graph_seed_and_tail_reserve(graph):
    _, db = graph
    with db:
        for i in range(1, 8):
            publish(graph, str(i))
        connect(
            graph, *(link(str(i), str(i + 1), reverse_weight=0) for i in range(1, 7))
        )
    query = dict(GRAPH, edges=[{"relation": "tag", "target_id": "1"}])
    items, cards = draw(graph, "temporary", seed_vectors=[query])
    assert audit(graph, "temporary")["query_counts"] == {"g": 1}
    assert cards["1"]["signals"]["g"]["raw"] == pytest.approx(0.3 * 0.7)
    assert "via_document_id" not in items["1"]
    assert cards["6"]["signals"]["g"]["raw"] == pytest.approx(0.3 * 0.7**6)
    assert items["6"]["via_document_id"] == "1"
    assert cards["7"]["prior"] == 0


def test_explicit_anchors_respect_restricted_seed_authorization(graph):
    core, db = graph
    with db:
        publish(graph, "movie")
        core.document(db, "app", "private", 1, {"parts": [GRAPH]}, 1)
        connect(graph, link("private", "movie", reverse_weight=0))
    anchor = dict(GRAPH, edges=[{"relation": "tag", "target_id": "private"}])
    for i, opts in enumerate(
        [{"seed_document_ids": ["private"]}, {"seed_vectors": [anchor]}]
    ):
        items, cards = draw(graph, f"denied-{i}", **opts)
        assert cards["movie"]["prior"] == 0
        assert "via_document_id" not in items["movie"]
        items, cards = draw(
            graph,
            f"allowed-{i}",
            **opts,
            eligibility={"mode": "allowlist", "document_ids": ["private", "movie"]},
        )
        assert cards["movie"]["prior"] > 0
        assert items["movie"]["via_document_id"] == "private"


def test_measured_zero_and_absent_graph_have_different_fusion_weights(graph):
    _, db = graph
    others = [f"other:{i}" for i in range(4)]
    with db:
        dense = dict(DENSE, vector=[0.8, 0.6])
        publish(graph, "a", dense, GRAPH)
        publish(graph, "b", dict(DENSE, vector=[0.75, sqrt(7) / 4]))
        publish(graph, "c", dense)
        for key in others:
            publish(graph, key)
        # Equal incoming degrees. Four smaller masses set Q75 to 3/7 of B's.
        connect(
            graph,
            link("source", "b", weight=7, reverse_weight=0),
            link("source", *others, weight=3, reverse_weight=0),
            link("unused", *others, weight=4, reverse_weight=0),
        )
    _, cards = draw(graph, "fusion", "source", seed_vectors=[DENSE])
    assert cards["a"]["signals"]["g"]["positive"] == 0
    assert cards["b"]["signals"]["g"]["positive"] == pytest.approx(0.70)
    assert cards["b"]["via_document_id"] == "source"
    assert "g" not in cards["c"]["signals"]
    assert cards["a"]["prior"] == pytest.approx(0.40)
    assert cards["b"]["prior"] == pytest.approx(0.725)
    assert cards["c"]["prior"] == pytest.approx(0.80)


def test_adaptive_shadow_screening_and_graph_retrieval_outside_dense_pool(graph):
    core, db = graph
    scope = ("app", "adaptive", 1)
    request = {
        "surface": "adaptive",
        "eligibility": {"mode": "public"},
        "seed_document_ids": ["source"],
        "seed_vectors": [DENSE],
        "limit": 2,
    }
    with db:
        engine.write_policy(
            db,
            *scope[:2],
            {
                "revision": 1,
                "actions": {"save": {"kind": "outcome", "weight": 1}},
                "objective": {"action": "save", "window_seconds": 5},
                "feed": {
                    "dense_first": True,
                    "adaptive": True,
                    "diverse": False,
                    "exploration": 0,
                },
            },
        )
        db.execute("INSERT INTO coverage VALUES ('app','adaptive',0,10000)")
        for key in ("hit", "miss"):
            publish(graph, key, dict(DENSE, vector=[0, 1]), GRAPH)
        connect(
            graph,
            link("source", "bridge", reverse_weight=0),
            link("bridge", "hit", reverse_weight=0),
        )
        # Each viewer sees two tied dense candidates and saves only the graph match.
        for i in range(200):
            now = 100 + i
            actor = {"kind": "user", "id": str(i)}
            body = dict(request, actor=actor, request_id=str(i))
            items = core.recommend(db, "app", body, now)["items"]
            assert all("via_document_id" not in item for item in items)
            events = []
            for item in items:
                doc = item["document_id"]
                data = {
                    "occurred_at": datetime.fromtimestamp(now + 1, UTC).isoformat(),
                    "document_id": doc,
                    "impression_token": item["impression_token"],
                }
                events.append(dict(data, event_id=f"{doc}-{i}", action="$visible"))
                if doc == "hit":
                    events.append(
                        dict(
                            data,
                            event_id=str(i),
                            action="save",
                            occurrence_id=str(i),
                            occurrence_revision=1,
                            status="confirmed",
                        )
                    )
            batch = {
                "surface": "adaptive",
                "actor": actor,
                "policy_revision": 1,
                "events": events,
            }
            results = engine.ingest(db, "app", batch, {"events", "outcomes"}, now + 1)
            assert all(r["status"] == "accepted" for r in results["results"])
    hit = next(c for c in audit(graph, "0")["candidates"] if c["document_id"] == "hit")
    assert set(hit["signals"]) == {"d"}
    assert hit["shadow_signals"]["g"]["via_document_id"] == "bridge"
    adaptive.step(db, scope, 400)
    report = rollout.status(db, scope)["report"]
    assert report["stage"] == "trial", report
    assert report["shared"]["without_space"]["g"]["actor_bootstrap_95"][0] > 0
    assert set(report["shared"]["spaces"]) == {"d", "g"}

    # Fill the dense shortlist with slightly closer distractors. Only the
    # challenger can propose the graph match through the admitted space.
    with db:
        for i in range(120):
            # Leave the dense 30th percentile at zero.
            publish(
                graph,
                f"extra:{i}",
                dict(DENSE, vector=[0.001 if i < 80 else 0, 1]),
                GRAPH,
            )
        for treatment, key in ((False, "control"), (True, "challenger")):
            actor_id = next(
                f"new-{i}"
                for i in range(200)
                if rollout.arm(scope, 1, f"user:new-{i}") == treatment
            )
            body = dict(request, actor={"kind": "user", "id": actor_id}, request_id=key)
            core.recommend(db, "app", body, 405)
            assert audit(graph, key)["feed"]["trial"]["arm"] == key
    baseline = audit(graph, "control")
    assert "hit" not in {c["document_id"] for c in baseline["candidates"]}
    learned = audit(graph, "challenger")
    assert learned["retrieval"]["retrieved_by_model"] >= 1
    assert "hit" in {slot["document_id"] for slot in learned["slots"]}

    # Run the trial to its scheduled close on a simulated clock. The same
    # feedback rule applies to both arms, independent of their assignment.
    with db:
        for i in range(500):
            key = f"trial-{i}"
            body = dict(request, actor={"kind": "user", "id": key}, request_id=key)
            slate = core.recommend(db, "app", body, 410)["items"]
            if not any(item["document_id"] == "hit" for item in slate):
                continue
            batch = {
                "actor": body["actor"],
                "surface": "adaptive",
                "policy_revision": 1,
                "events": [
                    {
                        "document_id": "hit",
                        "action": "save",
                        "status": "confirmed",
                        "occurred_at": datetime.fromtimestamp(411, UTC).isoformat(),
                        "occurrence_id": key,
                        "occurrence_revision": 1,
                        "event_id": key,
                    }
                ],
            }
            result = engine.ingest(db, "app", batch, {"events", "outcomes"}, 412)
            assert result["results"][0]["status"] == "accepted"
        db.execute("INSERT INTO experiment_coverage VALUES (?,?,?,400,420)", scope)
    adaptive.step(db, scope, 400 + rollout.DURATION + 10)
    status = rollout.status(db, scope)
    assert status["trials"][0]["status"] == "promoted", status
    assert status["active"] == 1
