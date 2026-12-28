"""Single writer per surface, with training in a read snapshot off the HTTP path."""

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager, closing

from . import bandit, learning, ranking, rollout, store
from .rollout import WHERE

INTERVAL = 300


def _erasures(db, app):
    row = db.execute("SELECT generation FROM erasures WHERE app=?", (app,)).fetchone()
    return row[0] if row else 0


def _claim(db, scope, now):
    token = secrets.token_hex(16)
    with db:
        row = db.execute(
            f"""UPDATE adaptive_state SET lease=?,expires=?
            WHERE {WHERE} AND frozen=0 AND (lease IS NULL OR expires<=?)
            AND policy_revision=(SELECT MAX(revision) FROM policies WHERE app=? AND surface=?)""",
            (token, now + 3600, *scope, now, *scope[:2]),
        )
        if row.rowcount:
            return token
    return None


def _work(db, scope, now, state, parent, trial):
    policy = learning._policy(db, scope)
    if trial:
        if now < trial["ends"] + trial["horizon"]:
            return None
        from .trial import assess

        outcome, result = assess(db, scope, trial, policy, now)
        return {"stage": outcome, "result": result}, None
    if state["last_fit"] is not None and now - state["last_fit"] < 3600:
        return None
    from . import validation

    history, counts = validation.records(db, scope, now)
    report = {"stage": "collecting", "counts": counts, "eligible": len(history)}
    if len(history) < state["last_count"] + 20:
        return report, None
    candidate = validation.evaluate(
        db, scope, policy, history, parent, report, state["last_fit"]
    )
    return report, candidate


def _start(db, scope, now, parent, logistic, report, candidate):
    blob, spec, readers = candidate
    version = db.execute(
        f"SELECT COALESCE(MAX(version),0)+1 FROM vw_versions WHERE {WHERE}", scope
    ).fetchone()[0]
    goal = learning._policy(db, scope)["objective"]
    spec["objective"] = goal["action"]
    meta = {
        "automatic": True,
        "mode": "personal" if readers else "signals",
        "version": version,
        "parent_version": parent,
        "shared_version": report["shared_version"] if readers else version,
        "feature_version": ranking.FEATURE_VERSION,
        "signals": spec,
        "validation": report,
        "scope": scope,
        "as_of": now,
    }
    db.execute(
        "INSERT INTO vw_versions VALUES (?,?,?,?,?,?,?)",
        (*scope, version, blob, store.packed(meta), now),
    )
    rollout.register_readers(db, scope, version, readers)
    db.execute(
        """INSERT INTO adaptive_trials(app,surface,policy_revision,version,parent,logistic,started,ends,horizon,status)
                  VALUES (?,?,?,?,?,?,?,?,?,'running')""",
        (
            *scope,
            version,
            parent,
            logistic,
            now,
            now + rollout.DURATION,
            goal["window_seconds"],
        ),
    )
    report.update(stage="trial", version=version)


def step(db, scope, now):
    token = _claim(db, scope, now)
    if not token:
        return
    try:
        with db:
            db.execute("BEGIN")
            erasures = _erasures(db, scope[0])
            state = rollout.state(db, scope)
            parent = bandit._active(db, scope)
            logistic = learning.active_version(db, *scope)
            trial = rollout.running(db, scope)
            result = _work(db, scope, now, state, parent, trial)
        if not result:
            return
        report, candidate = result
        with db:
            db.execute("BEGIN IMMEDIATE")
            if (
                rollout.state(db, scope)["lease"] != token
                or _erasures(db, scope[0]) != erasures
                or db.execute(
                    "SELECT MAX(revision) FROM policies WHERE app=? AND surface=?",
                    scope[:2],
                ).fetchone()[0]
                != scope[2]
                or bandit._active(db, scope) != parent
                or learning.active_version(db, *scope) != logistic
            ):
                return
            if trial:
                if trial["parent"] != parent or trial["logistic"] != logistic:
                    rollout.freeze(db, scope, "incumbent_changed")
                    return
                db.execute(
                    f"UPDATE adaptive_trials SET status=?,result=? WHERE {WHERE} AND version=?",
                    (
                        report["stage"],
                        store.packed(report["result"]),
                        *scope,
                        trial["version"],
                    ),
                )
                if report["stage"] == "promoted":
                    bandit._activate(db, scope, trial["version"])
            elif report["stage"] == "kept_incumbent":
                db.execute(
                    f"UPDATE adaptive_state SET last_fit=?,last_count=? WHERE {WHERE}",
                    (now, report["eligible"], *scope),
                )
                if candidate:
                    _start(db, scope, now, parent, logistic, report, candidate)
            db.execute(
                f"UPDATE adaptive_state SET report=? WHERE {WHERE}",
                (store.packed(report), *scope),
            )
    finally:
        with db:
            db.execute(
                f"UPDATE adaptive_state SET lease=NULL,expires=NULL WHERE {WHERE} AND lease=?",
                (*scope, token),
            )


def tick(path, now):
    with closing(store.connect(path)) as db:
        for scope in db.execute("""SELECT app,surface,policy_revision FROM adaptive_state s WHERE frozen=0
                AND policy_revision=(SELECT MAX(revision) FROM policies WHERE app=s.app AND surface=s.surface)""").fetchall():
            try:
                step(db, tuple(scope), now)
            except Exception:
                logging.getLogger(__name__).exception(
                    "Adaptive update failed, retaining incumbent"
                )


def lifespan(path, clock):
    @asynccontextmanager
    async def run(app):
        stop = asyncio.Event()

        async def watch():
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=INTERVAL)
                except TimeoutError:
                    try:
                        await asyncio.to_thread(tick, path, clock())
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Adaptive monitor unavailable"
                        )

        task = asyncio.create_task(watch())
        try:
            yield
        finally:
            stop.set()
            await task

    return run
