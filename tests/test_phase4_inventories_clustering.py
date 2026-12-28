"""Preserve greedy leader assignments and the historical meaning of each slate."""

import json
import zlib
from contextlib import closing
from datetime import UTC, datetime

import numpy as np
import pytest

from evals import ledger
from tiny_rec import cli, engine, feed, maintenance, store, vectors


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "catalog.sqlite"
    store.initialize(path)
    with closing(store.connect(path)) as conn:
        yield conn


def _serial_clusters(docs, options):
    """Original row-at-a-time matvec on the dense and hybrid fixtures below."""
    labels, leaders = {}, []
    banks = {}
    terms = []
    for doc in docs:
        key = doc["id"]
        tag = doc["metadata"].get(options.cluster_field)
        if isinstance(tag, str) and tag:
            labels[key] = "tag:" + tag
            continue
        center = dict(doc["center"])
        n = len(leaders)
        if n:
            if len(center) == 1:
                scores = banks["d"][:n] @ center["d"]
            else:
                # All hybrid rows have two dense centers and a one-hot sparse row.
                scores = np.zeros(n)
                for name, weight in options.space_weights.items():
                    if name == "s":
                        scores += weight * (
                            np.asarray(terms) == next(iter(center["s"]))
                        )
                    else:
                        scores += weight * (banks[name][:n] @ center[name]).astype(
                            float
                        )
                scores /= sum(options.space_weights.values())
            best = int(scores.argmax())
            if scores[best] >= options.similarity:
                labels[key] = leaders[best]
                continue
        for name, value in center.items():
            if name == "s":
                terms.append(next(iter(value)))
            else:
                if name not in banks:
                    banks[name] = np.empty((len(docs), len(value)), np.float32)
                banks[name][n] = value
        labels[key] = "doc:" + key
        leaders.append(labels[key])
    return labels


def _body(row, tag=None):
    return {
        "visibility": "public",
        "metadata": {"cluster": tag} if tag else {},
        "parts": [{"space_id": "d", "vector": row.tolist()}],
    }


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_dense_blocks_match_greedy_leaders_across_thresholds_and_ties(db, dtype):
    rng = np.random.default_rng(74)
    core = engine.Engine(vector_dtype=dtype)
    rows = vectors.unit(rng.normal(size=(2500, 37)))
    # Two distinct leaders score equally on the axis, within and across blocks.
    rows[:3] = 0
    rows[:3, 0] = [0.94, 0.94, 1]
    rows[:2, 1] = [np.sqrt(1 - 0.94**2), -np.sqrt(1 - 0.94**2)]
    rows[512] = rows[2]
    # Put a full block of pairs within rounding error of the cosine cutoff.
    anchors = rows[3:512]
    noise = rows[515:1024]
    noise -= np.sum(noise * anchors, axis=1, keepdims=True) * anchors
    rows[515:1024] = 0.9 * anchors + np.sqrt(0.19) * vectors.unit(noise)
    rows[1024:1536] = rows[:512]
    with db:
        for i, row in enumerate(rows):
            core.document(db, "app", f"d{i:04}", 1, _body(row))
    options = feed.Settings(similarity=0.9)
    base = core.catalog(db, "app")
    expected = _serial_clusters(base.public_docs, options)
    assert expected["d0002"] == expected["d0512"] == "doc:d0000"
    assert expected["d0001"] == "doc:d0001"
    assert feed.clusters(base.public_docs, options) == expected
    assert feed.CLUSTER_VERSION == "spaces-cosine-v2"

    # Replaced tagged rows and dropped leaders change the subsequent block cuts.
    with db:
        for i in range(7, len(rows), 67):
            core.document(db, "app", f"d{i:04}", 2, _body(rows[i], f"group-{i % 4}"))
        core.document(db, "app", "d0000", 2, None)
        core.document(db, "app", "d0003a", 1, _body(rows[3]))
    merged = core.catalog(db, "app")
    assert merged.delta is not None
    eligible = merged.select(merged.public, {"d0001", "d0018"})
    assert feed.clusters(eligible, options) == _serial_clusters(eligible, options)


def test_weighted_hybrid_blocks_match_greedy_leaders(db):
    core = engine.Engine()
    rng = np.random.default_rng(81)
    dense = rng.normal(size=(600, 13))
    tokens = rng.normal(size=(600, 3, 11))
    with db:
        for i in range(1200):
            j = i % 600
            body = _body(dense[j])
            body["parts"].extend(
                [
                    {
                        "space_id": "m",
                        "type": "multivector",
                        "vectors": tokens[j].tolist(),
                    },
                    {
                        "space_id": "s",
                        "type": "sparse",
                        "indices": [2**41 + (j % 7 if i < 1000 else (j + 1) % 7)],
                        "values": [1],
                    },
                ]
            )
            core.document(db, "app", f"d{i:04}", 1, body)
    docs = core.catalog(db, "app").public_docs
    options = feed.Settings(space_weights={"d": 0.7, "m": 0.4, "s": 0.3})
    expected = _serial_clusters(docs, options)
    assert expected["d0600"] == "doc:d0000"
    assert expected["d1000"] == "doc:d1000"
    assert feed.clusters(docs, options) == expected


@pytest.fixture
def mixed_catalog(db):
    core = engine.Engine()
    hide = {"kind": "state", "key": "hidden", "weight": -1, "control": "hide"}
    axes = np.eye(16)
    with db:
        engine.write_policy(
            db, "app", "home", {"revision": 1, "actions": {"hide": hide}}
        )
        for i in range(500):
            # Exactly three followers for d000. Tagged rows cannot join it.
            row = axes[0 if i < 4 else 1 + i % 15]
            tag = f"t{i % 23}" if i >= 250 else None
            core.document(db, "app", f"d{i:03}", 1 + i % 3, _body(row, tag), now=1 + i)
    return core, core.catalog(db, "app")


def _draw(db, core, key, now, hide=None):
    actor = {"kind": "user", "id": key}
    with db:
        if hide is not None:
            event = {
                "event_id": "hide-" + key,
                "action": "hide",
                "document_id": hide,
                "occurred_at": datetime.fromtimestamp(now - 1, UTC).isoformat(),
                "state_revision": 1,
                "value": True,
            }
            result = engine.ingest(
                db,
                "app",
                {
                    "actor": actor,
                    "surface": "home",
                    "policy_revision": 1,
                    "events": [event],
                },
                {"events"},
                now,
            )
            assert result["results"][0]["status"] == "accepted"
        request = {
            "request_id": key,
            "actor": actor,
            "surface": "home",
            "eligibility": {"mode": "public"},
            "limit": 8,
        }
        core.recommend(db, "app", request, now)
    row = db.execute(
        "SELECT audit FROM decisions WHERE request_id=?", (key,)
    ).fetchone()
    return store.loads(row[0])["feed"]


def _payload(db, key):
    return db.execute(
        "SELECT payload FROM feed_inventories WHERE id=?", (key,)
    ).fetchone()[0]


def test_delta_inventories_preserve_labels_publication_and_ledger(db, mixed_catalog):
    core, snap = mixed_catalog
    base = _draw(db, core, "base", 1000)["inventory"]
    assert isinstance(json.loads(zlib.decompress(_payload(db, base))), list)
    judgments = {"base": dict.fromkeys(snap.public, 1)}
    for actor, hidden in (("tagged", "d250"), ("follower", "d002"), ("leader", "d000")):
        info = _draw(db, core, actor, 2000, hidden)
        key = info["inventory"]
        assert key == store.digest(["delta-v1", base, [hidden]])
        payload = _payload(db, key)
        assert len(payload) < 1024
        delta = json.loads(zlib.decompress(payload))
        assert delta["base"] == base and delta["drop"] == [hidden]
        docs = snap.select(snap.public, {hidden})
        labels = feed.clusters(docs, feed.Settings())
        expected = {
            d["id"]: (d["revision"], labels[d["id"]], d["published"]) for d in docs
        }
        patch = (
            [[doc, *expected[doc]] for doc in ("d001", "d002", "d003")]
            if actor == "leader"
            else []
        )
        assert delta["patch"] == patch
        assert feed.load_inventory(db, "app", key) == expected
        groups = core.groups[key]
        assert groups.get(hidden) is None
        assert list(groups) == list(labels)
        assert list(groups.values()) == list(labels.values())
        assert len(groups) == len(labels)
        assert groups.cluster_count == info["eligible_clusters"]
        expected_codes = [groups.vocab[g] for g in labels.values()]
        np.testing.assert_array_equal(
            groups.codes_for(np.arange(len(docs))), expected_codes
        )
        assert info["eligible_clusters"] == len(set(labels.values()))
        assert info["eligible_count"] == len(expected) == 499
        judgments[actor] = dict.fromkeys(expected, 1)

    assert db.execute("SELECT COUNT(*) FROM feed_inventories").fetchone()[0] == 4
    report = ledger.evaluate(db, ("app", "home", 1), 3000, judgments=judgments)
    assert report["decisions"] == report["judged"] == 4
    assert report["requested"]["cluster_ndcg"]["n"] == 4
    assert report["inventory"]["returned"]["eligible"] == 500
    # A replacement leader adds a historical group to the 16 inferred and 23 tagged groups.
    assert report["inventory"]["cluster_visibility"]["eligible"] == 40


def test_prune_preserves_retained_delta_base(db, mixed_catalog, tmp_path, capsys):
    path = tmp_path / "catalog.sqlite"
    core, snap = mixed_catalog
    base = _draw(db, core, "expired", 1000)["inventory"]
    delta = _draw(db, core, "retained", 995_000, "d250")["inventory"]
    assert json.loads(zlib.decompress(_payload(db, delta)))["base"] == base
    summary = maintenance.prune(path, now=1_000_000, retention_seconds=5 * 86400)
    assert summary["decisions_deleted"] == 1
    assert summary["inventories_deleted"] == 0
    assert [r[0] for r in db.execute("SELECT request_id FROM decisions")] == [
        "retained"
    ]
    assert {r[0] for r in db.execute("SELECT id FROM feed_inventories")} == {
        base,
        delta,
    }
    grades = dict.fromkeys(snap.public - {"d250"}, 1)
    report = ledger.evaluate(
        db, ("app", "home", 1), 1_000_000, judgments={"retained": grades}
    )
    assert report["decisions"] == report["judged"] == 1
    assert report["inventory"]["returned"]["eligible"] == 499
    assert (
        cli.main(
            [
                "inspect",
                "--db",
                str(path),
                "--app",
                "app",
                "--surface",
                "home",
                "--revision",
                "1",
                "--request-id",
                "retained",
            ]
        )
        == 0
    )
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["audit"]["feed"]["inventory"] == delta
    assert all(item["document_id"] in grades for item in inspected["response"]["items"])


def test_load_legacy_inventory_and_reject_cross_app_base(db):
    legacy = [["a", 7, "tag:café", None], ["b", 3, "doc:b", 0.0]]
    with db:
        db.execute(
            "INSERT INTO feed_inventories VALUES ('old','app',?)",
            (zlib.compress(store.packed(legacy).encode()),),
        )
        db.execute(
            "INSERT INTO feed_inventories VALUES ('foreign','other',?)",
            (zlib.compress(b'{"base":"old","drop":[],"patch":[]}'),),
        )
    assert feed.load_inventory(db, "app", "old") == {
        "a": (7, "tag:café", None),
        "b": (3, "doc:b", 0.0),
    }
    with pytest.raises(ValueError, match="missing historical inventory"):
        feed.load_inventory(db, "other", "foreign")
