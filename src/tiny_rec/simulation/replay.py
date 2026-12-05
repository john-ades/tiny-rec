"""Run the synthetic trials against the live API and export their results."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np

from .. import learning
from ..engine import profile
from ..ranking import GraniteEncoder
from ..store import connect
from .fixtures import (
    ACTORS_PER_DAY,
    DAY,
    DAYS,
    DOCS_PER_TOPIC,
    DOMAINS,
    FIRST_FEED_DRAWS,
    LOOP_STEPS,
    LOOP_USERS,
    READER,
    START,
    VISITS_PER_ACTOR,
    Behavior,
    Host,
    SimClock,
    behavior,
    date,
    event,
    observations,
    outcome,
    policy,
    service,
    stream,
    topic_of,
)


def decision_audit(db, host, request):
    with closing(connect(db)) as conn:
        row = conn.execute(
            "SELECT audit,vw_version FROM decisions WHERE app=? AND request_id=?",
            (host.domain.app, request),
        ).fetchone()
    audit = json.loads(row["audit"])
    return {
        "vw_version": row["vw_version"],
        "model": audit["model_version"],
        "slots": audit["slots"],
        "candidate_count": len(audit["candidates"]),
    }


def first_feed(db, host, seed):
    interests = ((0, 1), (2, 3))
    matrix = np.zeros((2, 2))
    examples = []
    for group, topics in enumerate(interests):
        for i in range(FIRST_FEED_DRAWS):
            actor = f"cold:{host.domain.app}:{group}:{i}"
            host.onboard(actor, topics)
            request = f"first:{seed}:{group}:{i}"
            feed = host.feed(actor, request)
            audit = decision_audit(db, host, request)
            picked = [row["document_id"] for row in feed["items"]]
            if len(picked) != 5 or len(set(picked)) != 5:
                raise ValueError("Expected five distinct documents in the first feed")
            if [slot["document_id"] for slot in audit["slots"]] != picked or any(
                not 0 < slot["probability"] <= 1 for slot in audit["slots"]
            ):
                raise ValueError(
                    "VW's logged slate and returned recommendations must agree"
                )
            novel = [doc for doc in picked if not doc.endswith("-d00")]
            if len(novel) != len(picked):
                raise ValueError(
                    "The seed examples were excluded from the eligible pool"
                )
            for j, category in enumerate(interests):
                matrix[group, j] += sum(
                    topic_of(doc) in category for doc in novel
                ) / len(novel)
            if i == 0:
                examples.append(
                    {
                        "selected": [host.domain.topics[t].name for t in topics],
                        "first_feed_topics": [
                            host.domain.topics[topic_of(doc)].name for doc in picked
                        ],
                        "document_ids": picked,
                        "profile_revision": feed["profile_revision"],
                        "vw": audit,
                    }
                )
    matrix /= FIRST_FEED_DRAWS
    return {
        "topic_shares": matrix.tolist(),
        "draws_per_group": FIRST_FEED_DRAWS,
        "examples": examples,
        "passed": bool(
            matrix[0, 0] - matrix[1, 0] > 0.10 and matrix[1, 1] - matrix[0, 1] > 0.10
        ),
    }


def history(host, seed, world):
    rng = stream(seed, "history", host.domain.app, world)
    rows, oracle_sum, enrolled = 0, 0.0, 0
    for day in range(1 if world == "sparse" else DAYS):
        for person in range(2 if world == "sparse" else ACTORS_PER_DAY):
            at = START + day * DAY + person * 100
            actor = f"{world}:{host.domain.app}:{day}:{person}"
            host.clock.now = at + 9
            early, later = [], []
            # One visit per actor/document in this historical dataset removes ambiguous re-saves.
            docs = rng.choice(host.eligible, VISITS_PER_ACTOR, replace=False)
            for j, doc in enumerate(docs):
                visit = f"{actor}:{j}"
                interest = rng.random() < 0.40
                b = behavior(host.domain, interest, rng)
                early.extend(observations(host.domain, visit, str(doc), at, b))
                p = 0.35 if world == "null" else b.hidden_probability
                saved = rng.random() < p
                oracle_sum += p
                if saved:
                    later.append(outcome(host.domain, visit, str(doc), at + 60))
                rows += 1
            host.send(actor, early)
            host.clock.now = at + 60
            host.send(actor, later)
            enrolled += 1
    return {"generated": rows, "actors": enrolled, "oracle_mean": oracle_sum / rows}


def train_scope(db, host, seed, world):
    data = history(host, seed, world)
    as_of = START + (DAYS + 2) * DAY
    with closing(connect(db)) as conn:
        conn.execute(
            "INSERT INTO coverage(app,surface,start,end) VALUES (?,?,?,?)",
            (host.domain.app, host.surface, START, as_of),
        )
        conn.commit()
        trained = learning.train(
            conn, host.domain.app, host.surface, 1, as_of, seed=seed
        )
        conn.commit()
    expected = (
        "eligible"
        if world == "signal"
        else ("insufficient" if world == "sparse" else "rejected")
    )
    return {
        **data,
        **trained,
        "expected": expected,
        "passed": trained["status"] == expected,
    }


def backup(src, dst):
    with closing(sqlite3.connect(src)) as left, closing(sqlite3.connect(dst)) as right:
        left.backup(right)


def uncertainty(learned, fixed, rng):
    a, b = np.array(learned, dtype=float), np.array(fixed, dtype=float)
    boot = rng.choice(a, size=(2000, len(a))).mean(axis=1) - rng.choice(
        b, size=(2000, len(b))
    ).mean(axis=1)
    return {
        "learned_mean": float(a.mean()),
        "fixed_mean": float(b.mean()),
        "difference": float(a.mean() - b.mean()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "actors_per_arm": [len(a), len(b)],
    }


def score(db, host, actor, doc, visit):
    with closing(connect(db)) as c:
        return learning.score_visit(
            c,
            host.domain.app,
            host.surface,
            1,
            "user:" + actor,
            doc,
            visit,
            host.clock.now,
        )


def get_profile(db, host, actor, doc):
    with closing(connect(db)) as c:
        weights, _, trace = profile(
            c,
            host.domain.app,
            "user:" + actor,
            host.surface,
            policy(host.domain),
            host.clock.now,
        )
    return {"weight": float(weights.get(doc, 0.0)), "basis": trace.get(doc)}


def paired_signal_check(db, host):
    """Same document and early measurements, varying only the purposeful action."""
    at = START + (DAYS + 3) * DAY - 500
    doc = host.eligible[0]
    predictions = {}
    for detail in (False, True):
        actor = f"paired:{host.domain.app}:{int(detail)}"
        visit = f"visit:{actor}"
        host.clock.now = at + 9
        host.send(
            actor,
            observations(host.domain, visit, doc, at, Behavior(0.5, 5.0, detail, 0.0)),
        )
        host.clock.now = at + 25
        pred = score(db, host, actor, doc, visit)
        predictions["with_detail" if detail else "without_detail"] = (
            pred and pred["probability"]
        )
    low, high = predictions["without_detail"], predictions["with_detail"]
    return {
        **predictions,
        "action": host.domain.detail,
        "passed": low is not None and high is not None and high > low,
    }


def leakage_and_retry(db, host):
    actor = f"leakage:{host.domain.app}"
    doc = host.eligible[0]
    visit = f"visit:{actor}"
    at = START + (DAYS + 3) * DAY
    b = Behavior(0.13, 4, True, 0.82)
    host.clock.now = at + 9
    original = observations(host.domain, visit, doc, at, b)
    host.send(actor, original)
    host.clock.now = at + 25
    before = score(db, host, actor, doc, visit)
    host.clock.now = at + 60
    host.send(
        actor,
        [
            event(visit, doc, "progress", at + 60, suffix="late-progress", value=1.0),
            outcome(host.domain, visit, doc, at + 60),
        ],
    )
    after = score(db, host, actor, doc, visit)
    unchanged = bool(
        before
        and after
        and before["features"] == after["features"]
        and before["probability"] == after["probability"]
    )
    host.clock.now = at + DAY + 80

    def row_counts(conn):
        events = conn.execute(
            "SELECT COUNT(*) FROM events WHERE app=? AND actor=?",
            (host.domain.app, "user:" + actor),
        ).fetchone()[0]
        rows = learning.visits(conn, host.domain.app, host.surface, 1, host.clock.now)
        eligible = [
            r for r in rows if r["actor"] == "user:" + actor and r["visit_id"] == visit
        ]
        return events, len(eligible)

    with closing(connect(db)) as c:
        unknown_coverage = row_counts(c)[1]
        c.execute(
            "INSERT INTO coverage(app,surface,start,end) VALUES (?,?,?,?)",
            (host.domain.app, host.surface, at, host.clock.now),
        )
        c.commit()
        n_before, rows_before = row_counts(c)
    ack = host.send(actor, original, allow_duplicate=True)
    with closing(connect(db)) as c:
        n_after, rows_after = row_counts(c)
    duplicates = sum(r["status"] == "duplicate" for r in ack["results"])
    return {
        "features_and_prediction_unchanged": unchanged,
        "event_count_before_retry": n_before,
        "event_count_after_retry": n_after,
        "uncovered_training_rows": unknown_coverage,
        "training_rows_before_retry": rows_before,
        "training_rows_after_retry": rows_after,
        "original_probability": before["probability"] if before else None,
        "later_probability": after["probability"] if after else None,
        "duplicate_acks": duplicates,
        "passed": unchanged
        and n_before == n_after
        and duplicates == len(original)
        and rows_before == rows_after == 1
        and unknown_coverage == 0,
    }


def visit_loop(host, db, seed, person, *, trace=False):
    rng = stream(seed, "evaluation", host.domain.app, person)
    favorites = set(map(int, rng.choice(len(host.domain.topics), 2, replace=False)))
    actor = f"assigned:{person}" if not trace else "illustrated:member"
    # Every participant, including those who produce zero outcomes, has six opportunities.
    at = START + (DAYS + 6) * DAY + person * (DAY // 4)
    outcomes = 0
    seen, saved_docs = set(), set()
    narrative = None
    previous = None
    for step in range(LOOP_STEPS):
        host.clock.now = at + step * 80
        now = host.clock.now
        request = f"loop:{seed}:{actor}:{step}"
        fed = host.feed(actor, request)
        cards = fed["items"]
        host.send(
            actor,
            [
                {
                    "event_id": f"viewport:{actor}:{step}:{slot}",
                    "action": "$visible",
                    "document_id": card["document_id"],
                    "impression_token": card["impression_token"],
                    "occurred_at": date(now),
                }
                for slot, card in enumerate(cards)
            ],
        )
        if narrative is not None and "next_feed" not in narrative:
            narrative["next_feed"] = [i["document_id"] for i in cards]
            narrative["next_vw"] = decision_audit(db, host, request)
        # Position bias plus novelty; selection cannot inspect the trained propensity or utility.
        unvisited = [
            i for i in range(len(cards)) if cards[i]["document_id"] not in seen
        ] or list(range(len(cards)))
        weights = np.array([1 / (1 + i) for i in unvisited], dtype=float)
        chosen = cards[int(rng.choice(unvisited, p=weights / weights.sum()))]
        doc, token = chosen["document_id"], chosen["impression_token"]
        seen.add(doc)
        affinity = topic_of(doc) in favorites
        interested = rng.random() < (0.88 if affinity else 0.18)
        b = behavior(host.domain, interested, rng)
        visit = f"{actor}:{step}"
        early = observations(host.domain, visit, doc, now, b, token)
        host.clock.now = now + 9
        host.send(actor, early)
        host.clock.now = now + 25
        if trace and step == 0:
            inferred = score(db, host, actor, doc, visit)
            if inferred:
                inferred = {
                    k: v for k, v in inferred.items() if k != "impression_token"
                }
            narrative = {
                "actor": actor,
                "favorites": [host.domain.topics[t].name for t in sorted(favorites)],
                "request_id": request,
                "shown": [i["document_id"] for i in cards],
                "selected": doc,
                "early_observations": [
                    {"action": row["action"], "value": row.get("value", True)}
                    for row in early
                ],
                "prediction_at_cutoff": inferred,
                "weight_before": 0,
                "profile_after": get_profile(db, host, actor, doc),
                "vw": decision_audit(db, host, request),
            }
        # The preceding visit's delayed outcome is delivered after the following feed.
        new_outcome = rng.random() < b.hidden_probability
        if host.domain.app == "reader" and doc in saved_docs:
            new_outcome = False
        if new_outcome:
            saved_docs.add(doc)
            outcomes += 1
        if previous:
            d, v, t, occurred = previous
            host.send(actor, [outcome(host.domain, v, d, occurred, t)])
        previous = (doc, visit, token, now + 60) if new_outcome else None
    if previous:
        d, v, t, occurred = previous
        host.clock.now = occurred
        host.send(actor, [outcome(host.domain, v, d, occurred, t)])
    return outcomes, narrative


def closed_loop(domain, paths, clients, clocks, seed):
    hosts = {k: Host(clients[k], clocks[k], domain) for k in clients}
    assignment = stream(seed, "assignment", domain.app).permutation(LOOP_USERS)
    values, traces, versions = {}, {}, {}
    for arm, cohort in zip(
        ("fixed", "learned"), np.array_split(assignment, 2), strict=True
    ):
        values[arm] = [
            visit_loop(hosts[arm], paths[arm], seed, int(p))[0] for p in sorted(cohort)
        ]
        _, traces[arm] = visit_loop(
            hosts[arm], paths[arm], seed, LOOP_USERS, trace=True
        )
        trial_start = START + (DAYS + 6) * DAY
        trial_end = clocks[arm].now + DAY + 10
        with closing(connect(paths[arm])) as c:
            c.execute(
                "INSERT INTO coverage(app,surface,start,end) VALUES (?,?,?,?)",
                (domain.app, domain.surface, trial_start, trial_end),
            )
            c.commit()
            versions[arm] = [
                row[0]
                for row in c.execute(
                    """SELECT DISTINCT vw_version FROM decisions
                   WHERE app=? AND surface=? AND created>=? ORDER BY vw_version""",
                    (domain.app, domain.surface, trial_start),
                )
            ]
    result = uncertainty(
        values["learned"], values["fixed"], stream(seed, "interval", domain.app)
    )
    lo, hi = result["ci95"]
    result["frozen_vw_versions"] = versions
    result["verdict"] = (
        "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"
    )
    result["outcomes_per_actor"] = values
    result["steps_per_actor"] = LOOP_STEPS
    result["trace"] = traces
    return result


def run(output: Path, seed: int = 42) -> dict:
    """Run real HTTP, SQLite, Granite, VW and sklearn locally, writing only inside output."""
    from .report import write_report

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    encoder = GraniteEncoder()
    clock = SimClock()
    results = {
        "seed": seed,
        "catalog_documents_per_app": (DOCS_PER_TOPIC + 1) * 6,
        "eligible_documents_per_app": DOCS_PER_TOPIC * 6,
        "apps": {},
    }
    with tempfile.TemporaryDirectory(prefix=".simulation-", dir=output) as tmp:
        tmp = Path(tmp)
        db = tmp / "fixture.sqlite"
        with service(db, clock, encoder) as client:
            for domain in DOMAINS:
                print(
                    f"[simulation] {domain.app}: catalog, first feed and historical visits",
                    flush=True,
                )
                host = Host(client, clock, domain)
                clock.now = START
                host.install()
                cold = first_feed(db, host, seed)
                fit = train_scope(db, host, seed, "signal")
                results["apps"][domain.app] = {"first_feed": cold, "signal": fit}
            controls = {}
            for world in ("null", "sparse"):
                print(f"[simulation] {world} control", flush=True)
                host = Host(client, clock, READER, "control-" + world)
                host.install(catalog=False)
                controls[world] = train_scope(db, host, seed, world)
            results["controls"] = controls
        paths = {"fixed": db, "learned": tmp / "learned.sqlite"}
        backup(db, paths["learned"])
        with closing(connect(paths["learned"])) as c:
            for domain in DOMAINS:
                fit = results["apps"][domain.app]["signal"]
                if fit["status"] == "eligible":
                    learning.promote(c, domain.app, domain.surface, 1, fit["version"])
            c.commit()
        clocks = {k: SimClock() for k in paths}
        with (
            service(paths["learned"], clocks["learned"], encoder) as learned,
            service(db, clocks["fixed"], encoder) as fixed,
        ):
            for domain in DOMAINS:
                print(
                    f"[simulation] {domain.app}: leakage, retry and closed-loop ranking",
                    flush=True,
                )
                host = Host(learned, clocks["learned"], domain)
                app = results["apps"][domain.app]
                app["paired_signal"] = paired_signal_check(paths["learned"], host)
                app["leakage_retry"] = leakage_and_retry(paths["learned"], host)
                app["closed_loop"] = closed_loop(
                    domain, paths, {"fixed": fixed, "learned": learned}, clocks, seed
                )
                app["closed_loop"]["learned_active"] = (
                    app["signal"]["status"] == "eligible"
                )
        # A SQLite backup consolidates WAL and makes the trained store usable with the CLI.
        export = tmp / "export.sqlite"
        backup(paths["learned"], export)
        os.replace(export, output / "simulation.sqlite")
    checks = {
        f"{app}_{name}": data[name]["passed"]
        for app, data in results["apps"].items()
        for name in ("first_feed", "signal", "leakage_retry", "paired_signal")
    }
    for app, data in results["apps"].items():
        a, b = (data["closed_loop"]["trace"][arm] for arm in ("fixed", "learned"))
        checks[f"{app}_matched_trial"] = (
            data["closed_loop"]["frozen_vw_versions"] == {"fixed": [0], "learned": [0]}
            and a["shown"] == b["shown"]
            and a["early_observations"] == b["early_observations"]
            and a["vw"]["model"] == b["vw"]["model"] == b["next_vw"]["model"]
            and a["prediction_at_cutoff"]["version"] in (None, 0)
            and b["prediction_at_cutoff"]["version"] == data["signal"]["version"]
        )
    checks.update(
        {
            f"{world}_control": data["passed"]
            for world, data in results["controls"].items()
        }
    )
    results["checks"] = checks
    results["passed"] = all(checks.values())

    # Published metrics use eight decimal places across BLAS implementations. All gates
    # and confidence intervals were computed on the original full-precision values.
    def publish(value):
        if isinstance(value, dict):
            return {k: publish(v) for k, v in value.items()}
        if isinstance(value, list):
            return [publish(v) for v in value]
        return round(value, 8) if isinstance(value, float) else value

    published = publish(results)
    write_report(output, published)
    return published
