"""Serving side of adaptive trials. Runs in the same transaction as the decision."""

import json

from . import learning
from .store import digest, packed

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


def choose(db, scope, actor, now, strategy, info):
    from .bandit import _active

    version = _active(db, scope)
    trial = running(db, scope)
    if (
        trial
        and strategy == "dense"
        and trial["started"] <= now < trial["ends"] + trial["horizon"]
    ):
        if trial["parent"] != version or trial["logistic"] != learning.active_version(
            db, *scope
        ):
            freeze(db, scope, "incumbent_changed")
        else:
            key = (*scope, trial["version"], actor)
            row = db.execute(
                f"SELECT treatment FROM adaptive_actors WHERE {WHERE} AND version=? AND actor=?",
                key,
            ).fetchone()
            personal = db.execute(
                f"SELECT 1 FROM personal_readers WHERE {WHERE} AND version=? LIMIT 1",
                (*scope, trial["version"]),
            ).fetchone()
            if (
                not row
                and now < trial["ends"]
                and (not personal or supported(db, scope, trial["version"], actor))
            ):
                db.execute(
                    "INSERT INTO adaptive_actors VALUES (?,?,?,?,?,?,?)",
                    (*key, now, int(arm(scope, trial["version"], actor))),
                )
                row = (arm(scope, trial["version"], actor),)
            if row:
                info["trial"] = {
                    "version": trial["version"],
                    "arm": "challenger" if row[0] else "control",
                }
                if row[0]:
                    version = trial["version"]
    active = load(db, scope, version)
    if not active:
        return None
    meta = json.loads(active["diagnostics"])
    if meta.get("automatic"):
        if strategy != "dense":
            return None
        actual = actor_version(db, scope, version, actor, meta)
        if actual != version:
            info["reader_fallback"] = "shared"
            return load(db, scope, actual)
    return active
