"""Profile erasure, storage pruning and audit compaction for SQLite ledgers."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import zlib
from contextlib import closing
from pathlib import Path

from .engine import DECISION_TTL, _check_actor_key, _delete_actor, _trim_change_logs
from .store import connect, initialize, loads

_BATCH_SIZE = 500
_COMPACT_BYTES = 4 << 20


def _inventory_base(db, app, key):
    row = db.execute(
        "SELECT rowid FROM feed_inventories WHERE id=? AND app=?", (key, app)
    ).fetchone()
    if row is None:
        return None
    # With packed()'s sorted JSON keys the parent digest comes first. Read
    # only a prefix even for a million-row base or a large relabeling patch.
    with db.blobopen("feed_inventories", "payload", row[0], readonly=True) as blob:
        head = zlib.decompressobj().decompress(blob.read(1024), 256).lstrip()
        if head.startswith(b"["):
            return None
        match = re.match(rb'\{"base":"([a-f0-9]{64})",', head)
        if match:
            return match[1].decode("ascii")
        # Accept noncanonical JSON from older or external writers.
        blob.seek(0)
        raw = loads(blob.read())
        return raw.get("base") if isinstance(raw, dict) else None


def _keep_inventory(db, app, key):
    # The temporary table deduplicates shared bases and breaks cycles. Unlike
    # a process-wide Python set it can spill to disk on a long-lived ledger.
    while key:
        inserted = db.execute(
            "INSERT OR IGNORE INTO kept_inventories VALUES (?,?)", (app, key)
        )
        if not inserted.rowcount:
            break
        key = _inventory_base(db, app, key)


def _delete_decisions(db, keys, dry_run):
    if dry_run:
        return sum(
            db.execute(
                "SELECT COUNT(*) FROM impressions WHERE app=? AND request_id=?", key
            ).fetchone()[0]
            for key in keys
        )
    deleted = db.executemany(
        "DELETE FROM impressions WHERE app=? AND request_id=?", keys
    ).rowcount
    db.executemany("DELETE FROM decisions WHERE app=? AND request_id=?", keys)
    return deleted


def delete_profile(
    path,
    *,
    app: str,
    actor: str,
    vacuum: bool = False,
    dry_run: bool = False,
):
    """Erase or count all rows for a qualified user or guest in one app."""
    _check_actor_key(app, actor)
    if dry_run:
        # Preview an existing ledger without migrating it or taking the writer lock.
        if not Path(path).is_file():
            raise ValueError("Supply an existing database for a dry run.")
        connection = sqlite3.connect(
            Path(path).resolve().as_uri() + "?mode=ro", uri=True
        )
    else:
        initialize(path)
        connection = connect(path)
    with closing(connection) as db:
        with db:
            db.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
            counts = _delete_actor(db, app, actor, dry_run=dry_run)

        vacuumed = False
        if vacuum and not dry_run:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("VACUUM")
            vacuumed = True

    return {
        "dry_run": dry_run,
        "app": app,
        "actor": actor,
        "deleted": sum(counts.values()) > 0,
        "counts": counts,
        "vacuumed": vacuumed,
    }


def prune(
    path,
    *,
    now: float | None = None,
    retention_seconds: float = 30 * 86400,
    app: str | None = None,
    compact_audits: bool = False,
    vacuum: bool = False,
    dry_run: bool = False,
):
    """Purge expired decisions, inventories and edge tombstones and optionally compact audits.

    Never removes decisions still inside the 24h idempotency TTL, an open policy
    objective/experiment window, or a currently running adaptive trial.
    """
    current = time.time() if now is None else float(now)
    if retention_seconds < DECISION_TTL:
        raise ValueError(
            f"Retention must be at least {DECISION_TTL} seconds to preserve idempotent retries."
        )
    cutoff = current - retention_seconds
    initialize(path)

    with closing(connect(path)) as db:
        with db:
            db.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
            horizons: dict[tuple[str, str, int], float] = {}
            for row in db.execute("SELECT app, surface, revision, body FROM policies"):
                body = json.loads(row["body"])
                obj_w = body.get("objective", {}).get("window_seconds", 0)
                exp_w = body.get("experiment", {}).get("window_seconds", 0)
                horizons[row["app"], row["surface"], row["revision"]] = float(
                    max(DECISION_TTL, obj_w, exp_w)
                )

            running_trials: dict[tuple[str, str, int], float] = {
                (r["app"], r["surface"], r["policy_revision"]): float(r["started"])
                for r in db.execute(
                    "SELECT app, surface, policy_revision, started FROM adaptive_trials WHERE status='running'"
                )
            }

            db.execute(
                """CREATE TEMP TABLE kept_inventories(
                    app TEXT, id TEXT, PRIMARY KEY(app,id)) WITHOUT ROWID"""
            )
            protected = retained = deleted = impressions_deleted = compacted = 0
            if app is not None:
                # The report historically includes other apps in the retained
                # count. Their audits and inventory dependencies stay untouched.
                retained = db.execute(
                    "SELECT COUNT(*) FROM decisions WHERE app IS NOT ?", (app,)
                ).fetchone()[0]
            # Close the read cursor before modifying its source table. Updating
            # the audit leaves rowids stable, so a row cannot move between pages.
            last = float("-inf")
            while True:
                to_delete = []
                to_compact = []
                keep = set()
                size = 0
                first = last
                with closing(
                    db.execute(
                        """SELECT rowid, app, request_id, surface, policy_revision, created, audit
                           FROM decisions WHERE rowid > ? AND (? IS NULL OR app=?)
                           ORDER BY rowid LIMIT ?""",
                        (last, app, app, _BATCH_SIZE),
                    )
                ) as rows:
                    for row in rows:
                        last = row["rowid"]
                        row_app = row["app"]
                        scope = (row_app, row["surface"], row["policy_revision"])
                        created = float(row["created"])
                        if created < cutoff:
                            horizon = horizons.get(scope, DECISION_TTL)
                            trial = running_trials.get(scope)
                            if created < current - horizon and (
                                trial is None or created < trial
                            ):
                                to_delete.append((row_app, row["request_id"]))
                                continue
                            protected += 1
                        retained += 1
                        raw = row["audit"]
                        inv = loads(raw).get("feed", {}).get("inventory")
                        if inv:
                            keep.add((row_app, inv))
                        if (
                            compact_audits
                            and isinstance(raw, str)
                            and created < current - DECISION_TTL
                        ):
                            compacted += 1
                            if not dry_run:
                                blob = zlib.compress(raw.encode(), level=6)
                                to_compact.append((blob, row_app, row["request_id"]))
                                size += len(blob)
                                if size >= _COMPACT_BYTES:
                                    break
                if last == first:
                    break
                for row_app, key in keep:
                    _keep_inventory(db, row_app, key)
                if to_delete:
                    deleted += len(to_delete)
                    impressions_deleted += _delete_decisions(db, to_delete, dry_run)
                if to_compact:
                    db.executemany(
                        "UPDATE decisions SET audit=? WHERE app=? AND request_id=?",
                        to_compact,
                    )

            action = "SELECT COUNT(*) FROM" if dry_run else "DELETE FROM"
            stale = db.execute(
                f"""{action} feed_inventories
                    WHERE (? IS NULL OR app=?) AND NOT EXISTS (
                        SELECT 1 FROM kept_inventories AS k
                        WHERE k.app=feed_inventories.app AND k.id=feed_inventories.id)""",
                (app, app),
            )
            inventories_deleted = stale.fetchone()[0] if dry_run else stale.rowcount
            # Keep the (app, deleted_at) index seekable for a single tenant.
            scope = "" if app is None else " AND app=:app"
            expired = db.execute(
                f"{action} graph_edges WHERE alive=0 AND deleted_at < :cutoff{scope}",
                {"app": app, "cutoff": cutoff},
            )
            edge_tombstones_deleted = (
                expired.fetchone()[0] if dry_run else expired.rowcount
            )
            if not dry_run:
                for owner, generation in db.execute(
                    "SELECT app,generation FROM catalogs WHERE ? IS NULL OR app=?",
                    (app, app),
                ):
                    _trim_change_logs(db, owner, generation)

        vacuumed = False
        if vacuum and not dry_run:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("VACUUM")
            vacuumed = True

    return {
        "dry_run": dry_run,
        "cutoff": cutoff,
        "decisions_deleted": deleted,
        "impressions_deleted": impressions_deleted,
        "inventories_deleted": inventories_deleted,
        "edge_tombstones_deleted": edge_tombstones_deleted,
        "audits_compacted": compacted,
        "decisions_retained": retained,
        "protected_decisions": protected,
        "vacuumed": vacuumed,
    }
