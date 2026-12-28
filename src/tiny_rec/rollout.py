"""Plan adaptive trial assignments on a snapshot and commit them with the decision."""

import json

from . import learning
from .store import digest, loads, packed

WHERE = "app=? AND surface=? AND policy_revision=?"
TREATMENT = 0.10
DURATION = 14 * 86400


def state(db, scope):
    return db.execute(f"SELECT * FROM adaptive_state WHERE {WHERE}", scope).fetchone()


def running(db, scope):
    return db.execute(
        f"SELECT * FROM adaptive_trials WHERE {WHERE} AND status='running'", scope
    ).fetchone()


def freeze(db, scope, reason="operator"):
    db.execute(
        f"UPDATE adaptive_state SET frozen=1,lease=NULL,expires=NULL WHERE {WHERE}",
        scope,
    )
    db.execute(
        f"UPDATE adaptive_trials SET status='cancelled', result=? WHERE {WHERE} AND status='running'",
        (packed({"reason": reason}), *scope),
    )


def status(db, scope):
    from .bandit import _active

    config = state(db, scope)
    result = {"active": _active(db, scope), "enabled": bool(config)}
    if config:
        result["minimums"] = {
            "training": {"decisions": 20, "actors": 10, "actions": 5, "non_actions": 5},
            "validation": {
                "decisions": 100,
                "actors": 20,
                "actions": 10,
                "non_actions": 10,
            },
            "personal_prior_decisions": 10,
            "trial_per_arm": 30,
        }
        trials = []
        for row in db.execute(
            f"SELECT version,parent,started,ends,status,result FROM adaptive_trials WHERE {WHERE} ORDER BY version DESC",
            scope,
        ):
            arms = db.execute(
                f"SELECT treatment,COUNT(*) FROM adaptive_actors WHERE {WHERE} AND version=? GROUP BY treatment",
                (*scope, row["version"]),
            )
            trials.append(
                dict(
                    row,
                    result=json.loads(row["result"]),
                    enrolled={("challenger" if a else "incumbent"): n for a, n in arms},
                )
            )
        active = db.execute(
            f"SELECT diagnostics FROM vw_versions WHERE {WHERE} AND version=?",
            (*scope, result["active"]),
        ).fetchone()
        result["serving"] = (
            json.loads(active[0]).get("mode", "ccb") if active else "dense_first"
        )
        result.update(
            frozen=bool(config["frozen"]),
            last_fit=config["last_fit"],
            report=json.loads(config["report"]),
            trials=trials,
        )
    return result


def load(db, scope, version):
    if not version:
        return None
    row = db.execute(
        f"SELECT version,model,diagnostics FROM vw_versions WHERE {WHERE} AND version=?",
        (*scope, version),
    ).fetchone()
    if not row or not row["model"]:
        raise ValueError("Unavailable VW model")
    return row


def register_readers(db, scope, version, readers):
    """Only admit readers whose decisions still exist at publication."""
    db.executemany(
        f"""INSERT INTO personal_readers
            SELECT ?,?,?,?,? WHERE EXISTS (
                SELECT 1 FROM decisions WHERE {WHERE} AND actor=?)""",
        ((*scope, version, actor, *scope, actor) for actor in readers),
    )


def supported(db, scope, version, actor):
    return (
        db.execute(
            f"SELECT 1 FROM personal_readers WHERE {WHERE} AND version=? AND actor=?",
            (*scope, version, actor),
        ).fetchone()
        is not None
    )


def arm(scope, version, actor):
    return int(digest([*scope, version, actor])[:13], 16) / 2**52 < TREATMENT


def _manual_reader(db, scope, version, actor, meta):
    if meta.get("reader_allowlist"):
        return supported(db, scope, version, actor)
    # Older manual models have no allowlist. Training required a visible
    # impression by the cutoff. Pruning retains events, erasure removes them.
    return (
        db.execute(
            f"""SELECT 1 FROM events WHERE {WHERE} AND actor=? AND effective=1
            AND received<=? AND occurred<? AND json_extract(body,'$.action')='$visible'
            LIMIT 1""",
            (*scope, actor, meta["as_of"], meta["as_of"]),
        ).fetchone()
        is not None
    )


def actor_version(db, scope, version, actor, meta):
    if (
        meta.get("automatic")
        and meta["signals"]["personal"]
        and not supported(db, scope, version, actor)
    ):
        return meta["shared_version"]
    return version


def recover(db, scope, info):
    """Cancel a failed challenger or retreat one version from a failed incumbent."""
    from . import bandit

    freeze(db, scope, "scoring_error")
    if info.get("trial", {}).get("arm") == "challenger":
        return
    version = bandit._active(db, scope)
    if version:
        trial = db.execute(
            f"SELECT parent FROM adaptive_trials WHERE {WHERE} AND version=?",
            (*scope, version),
        ).fetchone()
        if trial:
            bandit._activate(db, scope, trial[0])


def _can_enroll(db, scope, trial, actor, now):
    version = trial["version"]
    # A personal trial stays restricted even after its last reader is erased.
    personal = db.execute(
        f"""SELECT EXISTS(SELECT 1 FROM personal_readers WHERE {WHERE} AND version=?)
            OR (SELECT json_extract(diagnostics, '$.signals.personal')
                FROM vw_versions WHERE {WHERE} AND version=?)""",
        (*scope, version, *scope, version),
    ).fetchone()[0]
    if personal and not supported(db, scope, version, actor):
        return False
    stop = now + trial["horizon"]
    if stop < trial["ends"]:
        return True
    # A post-deadline request may have committed first. Check the whole
    # assessment interval, including other draws skipped for this reason.
    for (raw,) in db.execute(
        f"""SELECT audit FROM decisions INDEXED BY decisions_actor
            WHERE {WHERE} AND actor=? AND created BETWEEN ? AND ?""",
        (*scope, actor, now, stop),
    ):
        info = loads(raw)["feed"]
        if (
            info.get("strategy") == "dense"
            and info.get("trial", {}).get("version") != version
        ):
            return False
    return True


def _matches_incumbent(db, scope, trial, version):
    return trial["parent"] == version and trial["logistic"] == learning.active_version(
        db, *scope
    )


def plan_choice(db, scope, actor, now, strategy, info, *, pending_ops=None):
    """Read model inputs without upgrading a WAL snapshot to a writer.

    An optional caller-owned list preserves planned actions if model loading
    raises and the caller must commit a fallback decision.
    """
    from .bandit import _active

    if pending_ops is None:
        pending_ops = []
    version = _active(db, scope)
    trial = running(db, scope)
    if (
        trial
        and strategy == "dense"
        and trial["started"] <= now < trial["ends"] + trial["horizon"]
    ):
        if not _matches_incumbent(db, scope, trial, version):
            pending_ops.append(("freeze", "incumbent_changed"))
        else:
            key = (*scope, trial["version"], actor)
            row = db.execute(
                f"SELECT treatment,enrolled FROM adaptive_actors WHERE {WHERE} AND version=? AND actor=?",
                key,
            ).fetchone()
            treatment = row["treatment"] if row else None
            if (
                now < trial["ends"]
                and (not row or now < row["enrolled"])
                and (row or _can_enroll(db, scope, trial, actor, now))
            ):
                if not row:
                    treatment = int(arm(scope, trial["version"], actor))
                pending_ops.append(("enroll", (*key, now, treatment)))
            if treatment is not None:
                info["trial"] = {
                    "version": trial["version"],
                    "arm": "challenger" if treatment else "control",
                }
                if treatment:
                    version = trial["version"]
    active = load(db, scope, version)
    if not active:
        return None, pending_ops
    meta = json.loads(active["diagnostics"])
    if meta.get("automatic"):
        if strategy != "dense":
            return None, pending_ops
        actual = actor_version(db, scope, version, actor, meta)
        if actual != version:
            info["reader_fallback"] = "shared"
            active = load(db, scope, actual)
    elif meta.get("mode") == "personal" and not _manual_reader(
        db, scope, version, actor, meta
    ):
        # A manual model has no separate shared version. Score only its
        # shared features without mutating the published model or diagnostics.
        info["reader_fallback"] = "shared"
        meta["signals"]["personal"] = False
        active = dict(active, diagnostics=packed(meta))
    return active, pending_ops


def apply_choice(db, scope, pending_ops):
    """Apply the one planned action under the decision's write lock.

    A stale plan returns False before mutating state so the caller can
    repeat the decision in its current transaction.
    """
    from .bandit import _active

    if not pending_ops:
        return True
    ((action, data),) = pending_ops
    trial = running(db, scope)
    if not trial:
        return False
    matches = _matches_incumbent(db, scope, trial, _active(db, scope))
    if action == "freeze":
        if matches:
            return False
        freeze(db, scope, data)
        return True
    if action != "enroll":
        raise ValueError("Unknown adaptive trial operation")
    version, actor, enrolled, treatment = data[3:]
    if (
        not matches
        or data[:3] != tuple(scope)
        or trial["version"] != version
        or not trial["started"] <= enrolled < trial["ends"]
    ):
        return False
    # Requests can finish in reverse order. Keep the first decision's time
    # even if the later one acquired the write lock first. Never change arm.
    row = db.execute(
        f"SELECT treatment,enrolled FROM adaptive_actors WHERE {WHERE} AND version=? AND actor=?",
        data[:5],
    ).fetchone()
    if row:
        if row["treatment"] != treatment:
            return False
        if enrolled < row["enrolled"]:
            db.execute(
                f"UPDATE adaptive_actors SET enrolled=? WHERE {WHERE} AND version=? AND actor=?",
                (enrolled, *data[:5]),
            )
    else:
        if not _can_enroll(db, scope, trial, actor, enrolled):
            return False
        db.execute("INSERT OR IGNORE INTO adaptive_actors VALUES (?,?,?,?,?,?,?)", data)
    return True


def choose(db, scope, actor, now, strategy, info):
    """Single-transaction counterpart for embedded callers."""
    ops = []
    try:
        active, _ = plan_choice(db, scope, actor, now, strategy, info, pending_ops=ops)
    finally:
        apply_choice(db, scope, ops)
    return active
