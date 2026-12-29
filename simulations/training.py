"""Simulation-only coverage of saved ratings and first VW candidate training."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager, closing, suppress

from tiny_rec import bandit, store

from .recommender import SURFACE, WINDOW, active_revision

INTERVAL = 15


class Monitor:
    """Cover outstanding displays while the local server is continuously up."""

    def __init__(self, path, apps):
        self.path = path
        self.apps = tuple(apps)
        self.last = time.time()
        self.starts = {}

    def tick(self):
        with closing(store.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            continuous = 0 <= now - self.last <= 3 * INTERVAL
            starts = {}
            for app in self.apps:
                scope = app, SURFACE, active_revision(db, app)
                start = self.starts.get(app, self.last) if continuous else now
                # This host owns all saved rating changes. Ignore displays
                # from earlier server lifetimes and windows already closed.
                first = db.execute(
                    """SELECT MIN(occurred) FROM events WHERE app=? AND surface=? AND policy_revision=?
                       AND occurred>=? AND occurred>? AND occurred<=? AND effective=1
                       AND json_extract(body,'$.action')='$visible'""",
                    (*scope, start, self.last - WINDOW, now),
                ).fetchone()[0]
                if first is None:
                    continue
                starts[app] = start
                previous = db.execute(
                    "UPDATE coverage SET end=? WHERE app=? AND surface=? AND start=? AND end=?",
                    (now, app, SURFACE, start, self.last),
                )
                if not previous.rowcount:
                    db.execute(
                        "INSERT INTO coverage VALUES (?,?,?,?)",
                        (app, SURFACE, start, now),
                    )
                # Only attempt a fit as new display windows close. The normal
                # training gates still apply. Never replace a reviewed candidate.
                if (
                    first + WINDOW <= now
                    and not db.execute(
                        "SELECT 1 FROM vw_versions WHERE app=? AND surface=? AND policy_revision=?",
                        scope,
                    ).fetchone()
                ):
                    bandit.train(db, *scope, now, mode="signals")
        self.last, self.starts = now, starts


def lifespan(path, datasets):
    @asynccontextmanager
    async def run(app):
        monitor = Monitor(path, datasets)
        stop = asyncio.Event()

        async def watch():
            while not stop.is_set():
                with suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=INTERVAL)
                try:
                    await asyncio.to_thread(monitor.tick)
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Simulation learning update failed"
                    )

        task = asyncio.create_task(watch())
        try:
            yield
        finally:
            stop.set()
            await task

    return run


def progress(db, app, uid):
    """Return only this account's display counts and the app's model state."""
    scope = app, SURFACE, active_revision(db, app)
    now = time.time()
    labels = {}
    bandit._rewards(db, scope, now, attribution=labels, actor_filter="user:" + uid)
    shown = [r for r in labels.values() if r["visible"] is not None]
    versions = bandit.versions(db, *scope)
    return {
        "displayed": len(shown),
        "pending": sum(r["visible"] + WINDOW > now for r in shown),
        "labeled": sum(r["label"] is not None for r in shown),
        "positive": sum(r["label"] == 1 for r in shown),
        "active": versions["active"],
        "trained": bool(versions["versions"]),
    }
