"""Safe storage pruning and audit compaction for long-running SQLite ledgers."""

from __future__ import annotations

import json
import time
import zlib
from contextlib import closing

from .engine import DECISION_TTL
from .store import connect, initialize, loads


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
    """Purge matured, expired decisions/inventories and optionally compact retained audits.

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

            to_delete: list[tuple[str, str]] = []
            to_compact: list[tuple[bytes, str, str]] = []
            kept_inventories: set[str] = set()
            protected = 0
            retained = 0

            for row in db.execute(
                "SELECT app, request_id, surface, policy_revision, created, audit FROM decisions"
            ):
                row_app = row["app"]
                scope = (row_app, row["surface"], row["policy_revision"])
                created = float(row["created"])
                raw_audit = row["audit"]

                if app is not None and row_app != app:
                    inv = loads(raw_audit).get("feed", {}).get("inventory")
                    if inv:
                        kept_inventories.add(inv)
                    retained += 1
                    continue

                horizon = horizons.get(scope, float(DECISION_TTL))
                trial_start = running_trials.get(scope)
                in_active_window = created >= current - horizon
                in_running_trial = trial_start is not None and created >= trial_start

                if created < cutoff and not in_active_window and not in_running_trial:
                    to_delete.append((row_app, row["request_id"]))
                    continue

                if created < cutoff and (in_active_window or in_running_trial):
                    protected += 1
                retained += 1
                parsed = loads(raw_audit)
                inv = parsed.get("feed", {}).get("inventory")
                if inv:
                    kept_inventories.add(inv)
                if (
                    compact_audits
                    and isinstance(raw_audit, str)
                    and created < current - DECISION_TTL
                ):
                    to_compact.append(
                        (
                            zlib.compress(raw_audit.encode(), level=6),
                            row_app,
                            row["request_id"],
                        )
                    )

            impressions_deleted = 0
            for d_app, req_id in to_delete:
                cnt = db.execute(
                    "SELECT COUNT(*) FROM impressions WHERE app=? AND request_id=?",
                    (d_app, req_id),
                ).fetchone()[0]
                impressions_deleted += cnt
                if not dry_run:
                    db.execute(
                        "DELETE FROM impressions WHERE app=? AND request_id=?",
                        (d_app, req_id),
                    )
                    db.execute(
                        "DELETE FROM decisions WHERE app=? AND request_id=?",
                        (d_app, req_id),
                    )

            if not dry_run and to_compact:
                db.executemany(
                    "UPDATE decisions SET audit=? WHERE app=? AND request_id=?",
                    to_compact,
                )

            inv_rows = (
                db.execute(
                    "SELECT id FROM feed_inventories WHERE app=?", (app,)
                ).fetchall()
                if app is not None
                else db.execute("SELECT id FROM feed_inventories").fetchall()
            )
            stale_inventories = [
                (r["id"],) for r in inv_rows if r["id"] not in kept_inventories
            ]
            if not dry_run and stale_inventories:
                db.executemany(
                    "DELETE FROM feed_inventories WHERE id=?", stale_inventories
                )

        vacuumed = False
        if vacuum and not dry_run:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("VACUUM")
            vacuumed = True

    return {
        "dry_run": dry_run,
        "cutoff": cutoff,
        "decisions_deleted": len(to_delete),
        "impressions_deleted": impressions_deleted,
        "inventories_deleted": len(stale_inventories),
        "audits_compacted": len(to_compact),
        "decisions_retained": retained,
        "protected_decisions": protected,
        "vacuumed": vacuumed,
    }
