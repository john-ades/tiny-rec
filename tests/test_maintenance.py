"""Batch boundaries must preserve transactional and inventory semantics."""

import json
import zlib
from contextlib import closing
from functools import partial

import pytest

from tiny_rec import maintenance, store


def _audit(key):
    return store.packed({"feed": {"inventory": key}})


def test_prune_pages_preserve_inventory_chain_and_other_apps(tmp_path, monkeypatch):
    path = tmp_path / "store.db"
    store.initialize(path)
    base, mid, leaf, stale, other = map(store.digest, range(5))
    snapshots = [
        (base, "a", [["x", 1, "tag:x", None], ["y", 1, "tag:y", None]]),
        (mid, "a", {"base": base, "drop": ["x"], "patch": []}),
        (leaf, "a", {"base": mid, "drop": ["y"], "patch": []}),
        (stale, "a", []),
        (other, "b", []),
    ]
    with closing(store.connect(path)) as db, db:
        db.executemany(
            "INSERT INTO feed_inventories VALUES (?,?,?)",
            (
                (key, app, zlib.compress(store.packed(raw).encode()))
                for key, app, raw in snapshots
            ),
        )
        db.executemany(
            "INSERT INTO decisions(app,request_id,created,audit) VALUES ('a',?,?,?)",
            (
                (str(i), 800_000 if i % 2 else 0, _audit(leaf if i % 2 else stale))
                for i in range(1_501)
            ),
        )
        db.executemany(
            "INSERT INTO impressions(token,app,request_id) VALUES (?,'a',?)",
            ((str(i), str(i)) for i in range(1_501)),
        )
        db.execute(
            "INSERT INTO decisions(app,request_id,created,audit) VALUES ('b','0',0,?)",
            (_audit(other),),
        )

    # Exercise both limits. The preview counts compressible rows but does
    # not compress them, so only the applied pass can hit the byte limit.
    monkeypatch.setattr(maintenance, "_COMPACT_BYTES", 2048)
    run = partial(
        maintenance.prune,
        path,
        now=1_000_000,
        retention_seconds=5 * 86400,
        app="a",
        compact_audits=True,
    )
    preview = run(dry_run=True)
    actual = run()
    assert actual == {**preview, "dry_run": False}
    assert actual["decisions_deleted"] == actual["impressions_deleted"] == 751
    assert actual["decisions_retained"] == 751
    assert actual["audits_compacted"] == 750
    assert actual["inventories_deleted"] == 1
    again = run()
    assert again["inventories_deleted"] == again["audits_compacted"] == 0
    with closing(store.connect(path)) as db:
        assert {row[0] for row in db.execute("SELECT id FROM feed_inventories")} == {
            base,
            mid,
            leaf,
            other,
        }
        assert db.execute("SELECT COUNT(*) FROM impressions").fetchone()[0] == 750
        assert (
            db.execute(
                "SELECT COUNT(*) FROM decisions WHERE app='a' AND typeof(audit)='blob'"
            ).fetchone()[0]
            == 750
        )
        assert db.execute("SELECT audit FROM decisions WHERE app='b'").fetchone()[
            0
        ] == _audit(other)


def test_prune_rolls_back_flushed_pages_on_late_error(tmp_path):
    path = tmp_path / "store.db"
    store.initialize(path)
    with closing(store.connect(path)) as db, db:
        db.executemany(
            "INSERT INTO decisions(app,request_id,created,audit) VALUES ('a',?,?,'{}')",
            ((str(i), 800_000 if i % 2 else 0) for i in range(500)),
        )
        db.execute(
            "INSERT INTO decisions(app,request_id,created,audit) VALUES ('a','bad',995000,'{')"
        )
    with pytest.raises(json.JSONDecodeError):
        maintenance.prune(
            path, now=1_000_000, retention_seconds=5 * 86400, compact_audits=True
        )
    with closing(store.connect(path)) as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM decisions WHERE typeof(audit)='text'"
            ).fetchone()[0]
            == 501
        )
