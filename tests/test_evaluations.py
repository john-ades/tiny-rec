"""Deterministic contracts, not simulated users or business outcomes."""

import json
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from evals.__main__ import check, main
from evals.causal import effect, off_policy
from evals.cohorts import Trajectories
from evals.ledger import evaluate
from evals.metrics import catalog, cluster_ndcg, prediction, ranking
from tiny_rec import bandit, cli, engine, feed, learning, store

SCOPE = ("test", "home", 1)
POLICY: dict = {
    "revision": 1,
    "actions": {
        "save": {"kind": "state", "weight": 1, "key": "star"},
        "open": {"kind": "observation", "weight": 0.1, "reducer": "presence"},
    },
    "objective": {"action": "save", "window_seconds": 30},
}


def part(i):
    return {
        "name": "t",
        "space_id": "fixture",
        "vector": np.eye(1, 384, k=int(i))[0].tolist(),
    }


@pytest.fixture
def service(tmp_path):
    path = tmp_path / "ledger.sqlite"
    store.initialize(path)
    svc = engine.Engine()
    with closing(store.connect(path)) as db:
        with db:
            for i in range(12):
                svc.document(
                    db,
                    "test",
                    str(i),
                    1,
                    {
                        "visibility": "public",
                        "parts": [part(str(i // 2))],
                    },
                    now=1,
                )
        yield db, svc, path


def request(db, svc, key="d", user="U", t=100, limit=5, **extra):
    body = {
        "request_id": key,
        "actor": {"kind": "user", "id": user},
        "surface": "home",
        "limit": limit,
        "eligibility": {"mode": "public"},
        "history_complete": True,
        **extra,
    }
    return svc.recommend(db, "test", body, t)


def audit(db, key="d"):
    return json.loads(
        db.execute("SELECT audit FROM decisions WHERE request_id=?", (key,)).fetchone()[
            0
        ]
    )


def send(db, item, action, eid, t, actor="U", received=None, **extra):
    event = {
        "event_id": eid,
        "occurred_at": datetime.fromtimestamp(t, UTC).isoformat(),
        "action": action,
        "document_id": item["document_id"],
        **extra,
    }
    if "impression_token" in item:
        event["impression_token"] = item["impression_token"]
    result = engine.ingest(
        db,
        "test",
        {
            "actor": {"kind": "user", "id": actor},
            "surface": "home",
            "policy_revision": 1,
            "events": [event],
        },
        {"events", "outcomes"},
        received or t,
    )
    assert result["results"][0]["status"] == "accepted"


def test_math():
    grades = {"a": 3, "b": 2, "c": 0}
    row = ranking(["c", "a"], grades, 2)
    assert row["mrr"] == row["precision"] == row["recall"] == 0.5
    assert 0 < row["ndcg"] < 1
    assert ranking(["a", "b"], grades, 2)["ndcg"] == 1
    assert ranking(["a"], {"a": 0}, 1)["ndcg"] is None
    assert cluster_ndcg(["a", "b"], grades, {"a": "x", "b": "x", "c": "y"}, 2) == 1
    assert catalog(set(grades), {"a": 2})["gini"] == pytest.approx(2 / 3)
    assert prediction([0, 1], [0, 1], 0.5)["brier"] == 0
    assert prediction([0, 0], [0.2, 0.1])["pr_auc_ap"] is None
    assert not check({"foo": None}, {"foo": {"min": 0}})["pass"]
    with pytest.raises(ValueError):
        ranking(["a", "a"], grades, 2)


def test_semantic_diversity_and_unseen(service):
    db, svc, _ = service
    engine.write_policy(db, "test", "home", POLICY)
    a = request(db, svc, limit=6)
    d = audit(db)
    assert len({int(i["document_id"]) // 2 for i in a["items"]}) == 6
    assert d["feed"]["eligible_clusters"] == 6
    assert a == request(db, svc, limit=6)
    for j, card in enumerate(a["items"]):
        send(db, card, "$visible", str(j), 101)
    b = request(db, svc, "d2", t=102, limit=6)
    assert {i["document_id"] for i in a["items"]}.isdisjoint(
        i["document_id"] for i in b["items"]
    )
    request(db, svc, "d3", t=103, limit=13)
    report = evaluate(db, SCOPE, 105)
    assert report["requested"]["avoidable_repeats"]["mean"] == 0
    assert report["at_k"]["5"]["unique_cluster_ratio"]["mean"] == 1
    assert report["at_k"]["5"]["ild"]["mean"] == 1
    assert report["inventory"]["visible"]["coverage"] == 0.5
    assert report["requested"]["attainable_fill"]["mean"] == 1
    assert db.execute("SELECT count(*) FROM feed_inventories").fetchone()[0] == 1
    assert report["cards"]["first_seen_success"]["n"] == 0
    assert json.dumps(report, allow_nan=False)


def test_discovery_attribution_and_corrections(service):
    db, svc, path = service
    engine.write_policy(db, "test", "home", POLICY)
    res = request(db, svc, seed_document_ids=["0"])
    snapshot = audit(db)
    pos = next(j for j, s in enumerate(snapshot["slots"]) if s["intent"] == "discovery")
    item = res["items"][pos]
    send(db, item, "$visible", "v", 101)
    send(db, item, "$visible", "dupview", 102)
    send(db, item, "save", "s", 105, value=True, state_revision=1)
    send(
        db,
        {"document_id": item["document_id"]},
        "save",
        "undo",
        111,
        received=170,
        value=False,
        state_revision=2,
    )
    assert evaluate(db, SCOPE, 140)["cards"]["discovery_success"]["n"] == 0
    db.execute("INSERT INTO coverage VALUES ('test','home',90,300)")
    before = evaluate(db, SCOPE, 140)
    assert before["cards"]["discovery_success"] == {"n": 1, "mean": 1}
    assert before["actors"]["time_to_first_attributed_outcome_s"]["mean"] == 5
    assert before["requested"]["serendipity"]["mean"] is None
    assert before["inventory"]["visible"]["exposed"] == 1
    assert evaluate(db, SCOPE, 180)["cards"]["discovery_success"]["mean"] == 0
    svc.document(db, "test", item["document_id"], 2, None)
    current = evaluate(
        db,
        SCOPE,
        181,
        judgments={
            "d": {str(i): int(str(i) == item["document_id"]) for i in range(12)}
        },
    )
    assert current["requested"]["recall"]["mean"] == 1
    assert current["inventory"]["visible"]["eligible"] == 12
    with pytest.raises(ValueError, match="exactly"):
        evaluate(db, SCOPE, 200, judgments={"d": {"0": 1}})
    db.commit()
    output = path.with_suffix(".json")
    args = [
        "report",
        "--db",
        str(path),
        "--app",
        "test",
        "--surface",
        "home",
        "--revision",
        "1",
        "--as-of",
        "180",
        "--output",
        str(output),
    ]
    assert main(args) == 0
    assert json.loads(output.read_text())["inventory"]["visible"]["eligible"] == 12
    with pytest.raises(SystemExit):
        main(args)


def test_unknown_history_empty_and_bad_assignment(service):
    db, svc, _ = service
    engine.write_policy(db, "test", "home", {"revision": 1, "actions": {}})
    request(db, svc, "empty", eligibility={"mode": "allowlist", "document_ids": []})
    request(db, svc, history_complete=False)
    r = evaluate(db, SCOPE, 110)
    assert r["requested"]["unseen"]["n"] == 0
    assert r["requested"]["empty"]["mean"] == 0.5
    assert r["evidence_all_history"]["attribution"]["missing_objective"]
    db.execute(
        "UPDATE decisions SET audit=json_set(audit,'$.slots[0].support','0x0') WHERE request_id='d'"
    )
    with pytest.raises(ValueError, match="inconsistent"):
        evaluate(db, SCOPE, 110)


def test_experiment_includes_unexposed_and_organic(service):
    db, svc, path = service
    policy = {
        **POLICY,
        "experiment": {
            "id": "exp",
            "control": "no_feed",
            "control_fraction": 0.5,
            "window_seconds": 50,
        },
    }
    engine.write_policy(db, "test", "home", policy)
    arms = {}
    for n in range(100):
        user = str(n)
        arm = feed.experiment(policy, "test", "user:" + user, "home")["arm"]
        if arm in arms:
            continue
        arms[arm] = user
        for j in range(2):
            response = request(db, svc, key=f"{n}.{j}", user=user, t=100 + j)
            assert bool(response["items"]) == (arm == "treatment")
        if arm == "control":
            send(
                db,
                {"document_id": "0"},
                "save",
                "s",
                112,
                actor=user,
                value=True,
                state_revision=1,
            )
        if len(arms) == 2:
            break
    assert len(arms) == 2
    assert evaluate(db, SCOPE, 130)["experiment"]["immature"] == 2
    db.execute("INSERT INTO coverage VALUES ('test','home',80,180)")
    assert evaluate(db, SCOPE, 175)["experiment"]["coverage_unknown"] == 2
    db.commit()
    assert (
        cli.main(
            [
                "coverage",
                "--db",
                str(path),
                "--app",
                "test",
                "--surface",
                "home",
                "--start",
                "80",
                "--end",
                "180",
                "--all-channels-revision",
                "1",
            ]
        )
        == 0
    )
    r = evaluate(db, SCOPE, 175)["experiment"]
    assert r["assigned"] == 2 and r["delta"] == -1 and r["control_mean"] == 1
    assert r["conclusion"] == "insufficient_evidence"
    assert bandit._rewards(db, SCOPE, 175)[1]["control_decisions"] == 2


def test_effect_and_off_policy():
    assert effect([0, 1] * 50, [1, 2] * 50, 0.5)["conclusion"] == "improvement"
    assert (
        effect([0, 1] * 50, [0, 1] * 50, 0.5, margin=0.3)["conclusion"]
        == "practically_equivalent"
    )
    assert (
        effect([0, 1] * 50, [1, 2] * 500, 0.5)["conclusion"] == "insufficient_evidence"
    )
    slot = [{"probability": 0.25}, {"probability": 0.5}]
    target = {
        "conditional": [0.5, 0.5],
        "support_verified": True,
        "q_logged": 1,
        "v_target": 2,
    }
    estimates = off_policy([(slot, 1, target), (slot, 1, target)])
    assert estimates["ess"] == 2 and estimates["ips"] == 2 and estimates["snips"] == 1
    assert estimates["doubly_robust"] == 2
    assert off_policy([(slot, 1, None)])["ips"] is None
    assert off_policy([(slot, None, target)])["ips"] is None


def test_preference_shift():
    tr = Trajectories()
    for history, doc in [(2, "b"), (4, "a")]:
        tr.add(
            "u",
            history,
            [doc],
            {"a": 1, "b": 0},
            1,
            {
                "baselines": {"nonpersonalized": ["b"]},
                "shift": {"id": 1, "at_interaction": 2, "new": ["a"], "stale": ["b"]},
            },
        )
    assert tr.report()["interactions_to_new_preference_hit"]["mean"] == 2
    assert tr.report()["interactions_to_first_personalization_gain"]["mean"] == 4


def test_temporal_models_and_training_copy(service):
    db, svc, path = service
    engine.write_policy(db, "test", "home", POLICY)
    db.execute("INSERT INTO coverage VALUES ('test','home',0,500)")
    for i in range(36):
        t = 100 if i < 30 else 220
        card = request(db, svc, key=f"r{i}", user=str(i), t=t, limit=2)["items"][0]
        send(db, card, "$visible", f"v{i}", t + 1, str(i))
        send(db, card, "open", f"o{i}", t + 2, str(i))
        if i % 2:
            send(
                db, card, "save", f"s{i}", t + 15, str(i), value=True, state_revision=1
            )
    assert learning.train(db, *SCOPE, 180)["version"] == 1
    assert bandit.train(db, *SCOPE, 180)["version"] == 1
    db.commit()
    r = evaluate(db, SCOPE, 300, train_end=180)["prediction"]
    assert r["models"][0]["n"] == 6 and r["curve"][-1]["visits"] == 30
    output = path.with_suffix(".json")
    assert (
        main(
            [
                "train-cost",
                "--db",
                str(path),
                "--app",
                "test",
                "--surface",
                "home",
                "--revision",
                "1",
                "--as-of",
                "300",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text())["vw"]["model_bytes"] > 0
    assert bandit.versions(db, *SCOPE)["active"] == 0
    assert len(learning.versions(db, *SCOPE)["versions"]) == 1


def test_strict_and_host_clusters(service):
    db, svc, _ = service
    engine.write_policy(
        db,
        "test",
        "home",
        {**POLICY, "feed": {"strict": True, "cluster_field": "family"}},
    )
    for i in range(12):
        svc.document(
            db,
            "test",
            str(i),
            2,
            {
                "visibility": "public",
                "metadata": {"family": "a" if i < 9 else "b"},
                "parts": [part(str(i))],
            },
            now=2,
        )
    result = request(db, svc)
    assert len(result["items"]) == 2
    assert audit(db)["feed"]["eligible_clusters"] == 2
    assert evaluate(db, SCOPE, 120)["requested"]["cluster_coverage"]["mean"] == 1


def test_coverage_budget_and_replay(service):
    db, svc, _ = service
    engine.write_policy(db, "test", "home", POLICY)
    for i in range(12, 120):
        svc.document(
            db,
            "test",
            str(i),
            1,
            {"visibility": "public", "parts": [part("0")]},
            now=1,
        )
    for i in range(10):
        request(db, svc, key=str(i), limit=6, seed_document_ids=["0"])
        rec = audit(db, str(i))
        assert len(rec["candidates"]) == 64
        assert (
            len({rec["candidates"][s["action_index"]]["cluster"] for s in rec["slots"]})
            == 6
        )


def test_public_seed_cluster_outside_eligible_inventory(service):
    db, svc, _ = service
    engine.write_policy(db, "test", "home", POLICY)
    for doc in ("0", "4"):
        svc.document(
            db,
            "test",
            doc,
            2,
            {
                "visibility": "public",
                "metadata": {"cluster": "gardening"},
                "parts": [part(doc)],
            },
            now=2,
        )
    request(
        db,
        svc,
        seed_document_ids=["0"],
        limit=2,
        eligibility={"mode": "allowlist", "document_ids": ["4", "6"]},
    )
    rec = audit(db)
    assert rec["feed"]["eligible_count"] == 2
    assert rec["feed"]["interest_weights"] == {"tag:gardening": 1}
    assert rec["slots"][0]["document_id"] == "4"
    assert rec["slots"][0]["intent"] == "interest"
    assert evaluate(db, SCOPE, 135)["requested"]["interest_coverage"]["mean"] == 1


def test_off_policy_separates_experiment_arms(service):
    db, svc, _ = service
    policy = {
        **POLICY,
        "experiment": {
            "id": "test",
            "control": "greedy",
            "control_fraction": 0.5,
            "window_seconds": 30,
        },
    }
    engine.write_policy(db, "test", "home", policy)
    db.execute("INSERT INTO coverage VALUES ('test','home',0,200)")
    targets = {}
    for arm in ("control", "treatment"):
        actor = next(
            str(i)
            for i in range(100)
            if feed.experiment(policy, "test", f"user:{i}", "home")["arm"] == arm
        )
        card = request(db, svc, key=arm, user=actor, limit=1)["items"][0]
        send(db, card, "$visible", f"v-{arm}", 101, actor)
        if arm == "treatment":
            send(db, card, "save", "s", 110, actor, value=True, state_revision=1)
        targets[arm] = {
            "conditional": [audit(db, arm)["slots"][0]["probability"]],
            "support_verified": True,
        }
    ope = evaluate(db, SCOPE, 140, targets=targets)["ope"]
    assert "ips" not in ope
    assert ope["by_arm"]["control"]["ips"] == 0
    assert ope["by_arm"]["treatment"]["ips"] == 1


def test_eval_rejects_invalid_boundaries(service):
    _, _, path = service
    args = [
        "report",
        "--db",
        str(path),
        "--app",
        "test",
        "--surface",
        "home",
        "--revision",
        "1",
        "--as-of",
        "150",
    ]
    for option in ("--train-end=nan", "--since=-inf", "--train-end=151"):
        with pytest.raises(SystemExit) as exc:
            main([*args, option])
        assert exc.value.code == 2
    for bound in ({"min": 2, "max": 1}, {"max": float("inf")}, {"min": True}):
        with pytest.raises(ValueError, match="invalid gate"):
            check({"a": 1}, {"a": bound})


def test_signup_is_an_example_not_a_discovery(service):
    db, svc, _ = service
    engine.write_policy(db, "test", "home", POLICY)
    for i in range(20):
        result = request(db, svc, str(i), limit=3, seed_document_ids=["0"])
        ids = [c["document_id"] for c in result["items"]]
        assert ids[0] == "1" and "0" not in ids
    # Still fill a one-item inventory, and distinguish never displayed from unknown.
    result = request(
        db,
        svc,
        "only",
        seed_document_ids=["0"],
        eligibility={"mode": "allowlist", "document_ids": ["0"]},
    )
    assert len(result["items"]) == 1
    assert not audit(db, "only")["candidates"][0]["unexpected"]


def test_one_save_has_one_meaning_even_if_the_undo_has_a_different_name(service):
    db, svc, _ = service
    policy = {
        **POLICY,
        "actions": {**POLICY["actions"], "remove": POLICY["actions"]["save"]},
    }
    engine.write_policy(db, "test", "home", policy)
    db.execute("INSERT INTO coverage VALUES ('test','home',0,300)")
    card = request(db, svc, limit=1)["items"][0]
    send(db, card, "$visible", "v", 101)
    send(db, card, "open", "o", 102, visit_id="visit")
    send(db, card, "save", "s", 115, value=True, state_revision=1)
    send(
        db,
        {"document_id": card["document_id"]},
        "remove",
        "r",
        120,
        received=160,
        value=False,
        state_revision=2,
    )
    for at, expected in [(150, 1), (170, 0)]:
        assert bandit._rewards(db, SCOPE, at)[0][0]["rewards"] == [expected]
        assert evaluate(db, SCOPE, at)["cards"]["label"]["mean"] == expected
        assert learning.visits(db, *SCOPE, at)[0]["label"] == expected


def test_gates_require_the_right_person():
    from evals.cases import run

    root = Path(__file__).parents[1] / "evals"
    # Cached model coverage is optional in an offline unit-test checkout.
    try_to_load_from_cache = pytest.importorskip(
        "huggingface_hub"
    ).try_to_load_from_cache

    from examples.granite_embeddings import GRANITE, REVISION

    if not isinstance(
        try_to_load_from_cache(GRANITE, "onnx/model.onnx", revision=REVISION), str
    ):
        pytest.skip("Pinned encoder not cached")
    rules = json.loads((root / "gates.json").read_text())
    report = run(json.loads((root / "cases.json").read_text()))
    for method in ("full", "nonpersonalized", "shuffled"):
        stats = report["methods"][method]
        assert check({"methods": {"full": stats}}, rules)["pass"] == (method == "full")


def test_offline_graph_gates_and_chart(tmp_path):
    pytest.importorskip("matplotlib")
    root = Path(__file__).parents[1] / "evals"
    out, plot = tmp_path / "graph.json", tmp_path / "graph.png"
    args = [
        "graph",
        "--gates",
        str(root / "graph-gates.json"),
        "--output",
        str(out),
        "--plot",
        str(plot),
    ]
    assert main(args) == 0
    report = json.loads(out.read_text())
    assert report["gates"]["pass"]
    assert report["cases"] == 40 and report["draws_per_case"] == 20
    assert report["k"] == 5 and len(report["tasks"]) == 5
    methods = report["methods"]
    assert methods["vw_signals"]["log_loss"] < methods["shuffled"]["log_loss"]
    assert methods["hybrid_graph"]["feed_ndcg"] > methods["random"]["feed_ndcg"]
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_graph_ratings_require_strictly_earlier_normalized_tags():
    from evals.ratings import _examples, _with_graph

    # Two viewers with identical histories rate the target at and after
    # the timestamp when its shared tag becomes known.
    ratings = [
        (1, "a", "x", 5),
        (1, "b", "x", 5),
        (1, "c", "x", 1),
        (3, "a", "y", 1),
        (4, "b", "y", 5),
        (4, "c", "y", 5),
    ]
    genres = {"x": {"art"}, "y": {"music"}}
    tags = [
        {"movieId": "y", "tag": "  New   wave", "timestamp": "3"},
        {"movieId": "x", "tag": "new WAVE", "timestamp": "2"},
        {"movieId": "x", "tag": "q", "timestamp": "1"},
        {"movieId": "y", "tag": "q", "timestamp": "1"},
        {"movieId": "y", "tag": "unused", "timestamp": "5"},
    ]
    _, later, _ = _examples(ratings, genres, {}, 2, 5, timed=True)
    baseline = [row[-1] for row in later]
    augmented = list(_with_graph(later, genres, {}, tags))
    assert [row.label for row in augmented] == [row.label for row in baseline]
    for row, original in zip(augmented, baseline, strict=True):
        assert row.candidate["prior"] == original.candidate["prior"]
        assert "graph" not in original.candidate["signals"]
    same, liked, disliked = [row.candidate["signals"]["graph"] for row in augmented]
    assert same["positive"] == same["negative"] == 0
    assert liked["positive"] > 0 and liked["via_document_id"] == "tag:new wave"
    assert disliked["negative"] < 0 and "via_document_id" not in disliked
    assert augmented == list(_with_graph(later, genres, {}, tags[:-1]))
    duplicate = {"movieId": "x", "tag": "New Wave", "timestamp": "3"}
    assert augmented == list(_with_graph(later, genres, {}, [*tags, duplicate]))


def test_retrieval_leaves_room_for_discovery(service):
    db, svc, _ = service
    engine.write_policy(db, "test", "home", POLICY)
    # 80 directions all close to the seed, but distinct from each other.
    # A pure top-64 retrieval would discard every out-of-interest item.
    for j in range(80):
        v = np.zeros(384)
        v[0], v[20 + j] = 0.85, np.sqrt(1 - 0.85**2)
        svc.document(
            db,
            "test",
            f"close{j}",
            1,
            {
                "visibility": "public",
                "parts": [{"name": "t", "space_id": "fixture", "vector": v.tolist()}],
            },
            now=1,
        )
    request(db, svc, seed_document_ids=["0"])
    rec = audit(db)
    assert len(rec["candidates"]) == 64
    cards = [rec["candidates"][s["action_index"]] for s in rec["slots"]]
    assert sum(c["unexpected"] for c in cards) == 1
    assert cards[0]["interests"]


def test_same_request_without_save_with_save_and_after_undo(service):
    db, svc, _ = service
    engine.write_policy(db, "test", "home", POLICY)
    card = request(
        db, svc, limit=1, eligibility={"mode": "allowlist", "document_ids": ["0"]}
    )["items"][0]
    send(db, card, "$visible", "shown", 101)

    def pick(i):
        # Don't let request replay or a new random seed hide a change in ranking.
        db.execute("SAVEPOINT probe")
        result = request(db, svc, f"next-{i}", t=110, limit=1)
        db.execute("ROLLBACK TO probe")
        db.execute("RELEASE probe")
        return result["items"][0]["document_id"]

    before = [pick(i) for i in range(12)]
    assert set(before) != {"1"}
    send(db, card, "save", "bookmark", 102, value=True, state_revision=1)
    assert {pick(i) for i in range(12)} == {"1"}
    send(db, card, "save", "undo", 103, value=False, state_revision=2)
    assert [pick(i) for i in range(12)] == before
