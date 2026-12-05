"""Weekly review of frozen serving policies, using a private training snapshot."""

import asyncio
import json
import logging
import tempfile
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from . import bandit, learning
from .store import connect

logger = logging.getLogger(__name__)


def _head(db, key):
    return (
        db.execute(
            "SELECT COALESCE(max(version),0) FROM scorers WHERE app=? AND surface=? AND policy_revision=?",
            key,
        ).fetchone()[0],
        learning.active_version(db, *key),
        db.execute(
            "SELECT COALESCE(max(version),0) FROM vw_versions WHERE app=? AND surface=? AND policy_revision=?",
            key,
        ).fetchone()[0],
        bandit.status(db, *key)["active"],
    )


def weekly(path, as_of, seed=42):
    """Readers and event writers continue while models train on a SQLite backup."""
    week = datetime.fromtimestamp(as_of, UTC).strftime("%G-W%V")
    reports = []
    with closing(connect(path)) as live:
        live.execute("""CREATE TABLE IF NOT EXISTS checks (
            app TEXT,surface TEXT,revision INTEGER,week TEXT,report TEXT,
            PRIMARY KEY(app,surface,revision,week))""")
        keys = [
            tuple(r)
            for r in live.execute("""SELECT app,surface,max(revision) FROM policies
                   GROUP BY app,surface""")
        ]

        def checked(key):
            return live.execute(
                "SELECT 1 FROM checks WHERE app=? AND surface=? AND revision=? AND week=?",
                (*key, week),
            ).fetchone()

        keys = [key for key in keys if not checked(key)]
        if not keys:
            return {"week": week, "checked": []}
        with (
            tempfile.TemporaryDirectory(prefix="tiny-rec-weekly-") as tmp,
            closing(connect(Path(tmp) / "snapshot.sqlite")) as shadow,
        ):
            live.backup(shadow)
            for key in keys:
                before = _head(shadow, key)
                with shadow:
                    lr = learning.train(shadow, *key, as_of, seed=seed)
                    vw = bandit.update(shadow, *key, as_of, seed=seed)
                report = {"scope": list(key), "week": week, "logistic": lr, "vw": vw}
                with live:
                    live.execute("BEGIN IMMEDIATE")
                    revision = live.execute(
                        "SELECT max(revision) FROM policies WHERE app=? AND surface=?",
                        key[:2],
                    ).fetchone()[0]
                    if checked(key) or revision != key[2] or _head(live, key) != before:
                        continue
                    # Only newly evaluated artifacts cross back. User events and
                    # authorization data always belong to the live database.
                    for table, earliest in (
                        ("scorers", before[0]),
                        ("vw_versions", before[2]),
                    ):
                        new = shadow.execute(
                            f"SELECT * FROM {table} WHERE app=? AND surface=? AND policy_revision=? AND version>?",
                            (*key, earliest),
                        ).fetchall()
                        for row in new:
                            marks = ",".join("?" for _ in row)
                            live.execute(
                                f"INSERT INTO {table} VALUES ({marks})", tuple(row)
                            )
                    if vw.get("active", 0) != before[3]:
                        live.execute(
                            "INSERT OR REPLACE INTO vw_active VALUES (?,?,?,?)",
                            (*key, vw["active"]),
                        )
                    live.execute(
                        "INSERT INTO checks VALUES (?,?,?,?,?)",
                        (*key, week, json.dumps(report)),
                    )
                    reports.append(report)
    return {"week": week, "checked": reports}


async def schedule(path):
    """On a running service, review on Sundays between 03:00 and 04:00 UTC."""
    while True:
        now = time.time()
        when = datetime.fromtimestamp(now, UTC)
        if when.weekday() == 6 and when.hour == 3:
            try:
                await asyncio.to_thread(weekly, path, now)
            except Exception:
                logger.exception("Weekly model check failed")
        await asyncio.sleep(300)
