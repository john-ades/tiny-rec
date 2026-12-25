"""Read a consistent snapshot of a single application, surface and policy revision."""

import json
import zlib
from collections import Counter, defaultdict
from functools import lru_cache

from tiny_rec import bandit, learning, store

from . import causal, models
from .cohorts import Trajectories
from .metrics import (
    avg,
    catalog,
    cluster_ndcg,
    distribution,
    diversity,
    inter_user_overlap,
    jaccard,
    ranking,
    ratio,
    summarize,
)

CHECKPOINTS = (0, 1, 2, 3, 5, 10, 20, 50, 100)


def _events(db, scope, as_of, policy):
    negative = set()
    seen = {}
    first_seen = {}
    status = Counter()
    for row in db.execute(
        """SELECT token,body,effective,actor,document_id,occurred,received,surface,policy_revision
                  FROM events WHERE app=? AND occurred<=? AND received<=? ORDER BY occurred,event_id""",
        (scope[0], as_of, as_of),
    ):
        token, body, effective, actor, doc, at, _received, s, v = row
        event = json.loads(body)
        action = event["action"]
        if effective and action == "$visible":
            seen.setdefault(token, at)
            first_seen.setdefault((actor, doc), token)
        if (s, v) != scope[1:]:
            continue
        status["accepted" if effective else "ignored"] += 1
        if (
            effective
            and token
            and policy["actions"].get(action, {}).get("weight", 0) < 0
            and event.get("value", True)
            and event.get("status") != "retracted"
        ):
            negative.add(token)
    return negative, seen, first_seen, dict(status)


def _slate(audit, response, inventory):
    pool = audit["candidates"]
    slots = audit["slots"]
    result = []
    taken = set()
    for slot, item in zip(slots, response["items"], strict=True):
        i = slot["action_index"]
        if not 0 <= i < len(pool):
            raise ValueError("bad action index")
        c = pool[i]
        doc = c["document_id"]
        bits = int(slot["support"], 16)
        if (
            not bits & (1 << i)
            or bits >> len(pool)
            or any(bits & (1 << j) for j in taken)
            or not 0 < slot["probability"] <= 1
            or doc != slot["document_id"]
            or doc != item["document_id"]
            or inventory.get(doc, ())[:2] != (item["document_revision"], c["cluster"])
            or c["document_revision"] != item["document_revision"]
        ):
            raise ValueError("inconsistent assignment, support or eligibility")
        taken.add(i)
        result.append(c)
    return result


def _quality(cards, slots, info, k, pool, grades, inv):
    ids = [c["document_id"] for c in cards]
    metrics = diversity(cards[:k], slots[:k], info, k)
    if grades is not None:
        metrics.update(ranking(ids, grades, k))
        metrics["cluster_ndcg"] = cluster_ndcg(
            ids, grades, {d: v[1] for d, v in inv.items()}, k
        )
        greedy = sorted(pool, key=lambda c: -c["prior"])
        ref = ranking([c["document_id"] for c in greedy], grades, k)
        metrics["greedy_ndcg"] = ref["ndcg"]
        if metrics["ndcg"] is not None:
            metrics["gain_over_greedy"] = metrics["ndcg"] - ref["ndcg"]
        metrics["candidate_recall"] = ranking(
            [c["document_id"] for c in pool], grades, max(1, len(pool))
        )["recall"]
        if len(pool) <= 64:
            metrics["candidate_recall_64"] = metrics["candidate_recall"]
    return metrics


def evaluate(
    db,
    scope,
    as_of,
    *,
    since=None,
    judgments=None,
    targets=None,
    references=None,
    train_end=None,
    margin=None,
    ks=(1, 3, 5, 10, 20),
):
    scope = tuple(scope)
    policy = learning._policy(db, scope)
    objective = policy.get("objective")
    weight = policy["actions"][objective["action"]]["weight"] if objective else 0
    labels = {}
    _, counts = bandit._rewards(db, scope, as_of, attribution=labels)
    negative, seen, first_seen, events = _events(db, scope, as_of, policy)

    # Keep raw candidate arrays out of the accumulated report state.
    def decisions():
        for row in db.execute(
            """SELECT actor,created,request_id,response,audit FROM decisions
            WHERE app=? AND surface=? AND policy_revision=? AND created<=? ORDER BY created,rowid""",
            (*scope, as_of),
        ):
            r = dict(row)
            r["response"] = json.loads(r["response"])
            r["audit"] = store.loads(r["audit"])
            yield r

    @lru_cache(maxsize=8)
    def inventory(key):
        row = db.execute(
            "SELECT payload FROM feed_inventories WHERE id=? AND app=?", (key, scope[0])
        ).fetchone()
        if not row:
            raise ValueError("missing historical inventory")
        return {
            i: (rev, g, born) for i, rev, g, born in json.loads(zlib.decompress(row[0]))
        }

    trajectories = Trajectories()
    all_docs = set()
    delivery = {}
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='delivery_counts'"
    ).fetchone():
        delivery = {
            status + ("/" + code if code else ""): n
            for status, code, n in db.execute(
                """
            SELECT status,code,sum(n) FROM delivery_counts WHERE app=? AND surface=? AND policy_revision=?
            AND hour<? GROUP BY status,code""",
                (*scope, int(as_of // 3600)),
            )
        }
    # Define popularity from a window strictly preceding the evaluation period.
    prior = Counter()
    if since is not None:
        prior.update(
            dict(
                db.execute(
                    """SELECT document_id,count(distinct token) FROM events
            WHERE app=? AND surface=? AND effective=1 AND occurred<? AND received<?
            AND json_extract(body,'$.action')='$visible' GROUP BY document_id""",
                    (*scope[:2], since, since),
                )
            )
        )
    retention = defaultdict(list)
    activity = defaultdict(list)
    all_groups = set()
    views = Counter()
    groups = Counter()
    returns = Counter()
    feeds = defaultdict(set)
    actor_groups = defaultdict(set)
    per_user = defaultdict(list)
    previous = {}
    returned = defaultdict(set)
    exposure = defaultdict(list)
    by_position = defaultdict(list)
    by_k = defaultdict(list)
    segments = defaultdict(list)
    timing = defaultdict(list)
    probabilities = []
    first: dict[str, float] = {}
    last: dict[str, float] = {}
    first_outcome = {}
    discoveries = Counter()
    samples = defaultdict(list)
    slots_data = []
    assignments = []
    delays = {}
    opportunities = Counter()
    skipped = 0
    judged = 0
    seen_keys = set()
    unmatched = set(judgments or {}) | set(targets or {}) | set(references or {})
    trial_rows = []
    for row in decisions():
        u, at, key = row["actor"], row["created"], row["request_id"]
        audit = row["audit"]
        response = row["response"]
        info = audit.get("feed")
        if policy.get("experiment"):
            trial_rows.append(
                {
                    "actor": u,
                    "created": at,
                    "audit": {
                        "feed": {"experiment": (info or {}).get("experiment")},
                        "model_version": audit.get("model_version"),
                        "logistic_version": audit.get("logistic_version"),
                    },
                }
            )
        ids = {i["document_id"] for i in response["items"]}
        overlap = jaccard(ids, previous[u]) if u in previous else None
        repeat = ratio(len(ids & returned[u]), len(ids))
        previous[u] = ids
        returned[u].update(ids)
        if since is not None and at < since:
            continue
        if not info:
            skipped += 1
            continue
        unmatched.discard(key)
        inv = inventory(info["inventory"])
        if info["inventory"] not in seen_keys:
            all_docs.update(inv)
            all_groups.update(g for _, g, _ in inv.values())
            seen_keys.add(info["inventory"])
        slots = audit["slots"]
        pool = audit["candidates"]
        items = _slate(audit, response, inv)
        if len(ids) != len(items) or len(inv) != info["eligible_count"]:
            raise ValueError("invalid inventory or duplicate documents")
        grades = (judgments or {}).get(key)
        if grades is not None:
            if set(grades) != set(inv):
                raise ValueError(
                    f"{key}: judgments must cover exactly the eligible IDs"
                )
            judged += 1
        limit = info["requested"]
        first.setdefault(u, at)
        last[u] = at
        feeds.setdefault(u, set())
        actor_groups.setdefault(u, set())
        activity[u].append(at)
        returns.update(ids)
        for timer, ms in audit["timing_ms"].items():
            timing[timer].append(ms)
        for k in ks:
            if k <= limit:
                by_k[k].append(_quality(items, slots, info, k, pool, grades, inv))
        metrics = _quality(items, slots, info, limit, pool, grades, inv)
        metrics.update(
            trajectories.add(
                u,
                info["history_size"],
                [c["document_id"] for c in items],
                grades,
                limit,
                (references or {}).get(key, {}),
            )
        )
        metrics.update(
            previous_feed_overlap=overlap,
            previously_returned=repeat,
            pool_clusters=len({c["cluster"] for c in pool}),
            pool_cluster_coverage=ratio(
                len({c["cluster"] for c in pool}),
                min(len(pool), info["eligible_clusters"]),
            ),
        )
        data = []
        rewards: list[float] = []
        for pos, (c, s, item) in enumerate(
            zip(items, slots, response["items"], strict=True), 1
        ):
            doc = c["document_id"]
            token = item["impression_token"]
            probabilities.append(s["probability"])
            visible = seen.get(token)
            if visible is not None and visible < at:
                visible = None
            attribution = labels.get(token, {})
            label = attribution.get("label")
            positive = label if weight > 0 else None
            if label is not None:
                rewards.append(label * weight)
            first_here = visible is not None and first_seen[u, doc] == token
            confirmed = first_here and info["history_complete"]
            discover = confirmed and not c["interacted"] and c["unexpected"] is True
            entry = {
                "visible": visible is not None,
                "label": label,
                "negative": token in negative if visible is not None else None,
                "repeat_view": not first_here if visible is not None else None,
                "first_logged_success": positive if first_here else None,
                "first_seen_success": positive if confirmed else None,
                "discovery_success": positive if discover else None,
                "exploration_success": positive if s["intent"] == "discovery" else None,
                "fresh_success": positive if c["fresh"] else None,
                "prior_exposures": c["exposures"],
                "seconds_since_visible": at - c["last_visible"]
                if c["last_visible"] is not None
                else None,
            }
            if positive:
                event_time = attribution["outcome_at"]
                first_outcome[u] = min(first_outcome.get(u, event_time), event_time)
                discoveries[u] += int(discover)
                entry["exposures_to_success"] = c["exposures"] + 1
            if confirmed and positive is not None and c["unexpected"] is not None:
                opportunities[u] += 1
            if visible is not None:
                views[doc] += 1
                groups[c["cluster"]] += 1
                feeds[u].add(doc)
                actor_groups[u].add(c["cluster"])
                if c["published"] is not None and visible >= c["published"]:
                    delays[doc] = min(
                        delays.get(doc, float("inf")), visible - c["published"]
                    )
                exposure[c["exposures"] + 1].append(entry)
            by_position[pos].append(entry)
            slots_data.append(entry)
            data.append(entry)
        slate_reward = sum(rewards) if rewards and len(rewards) == len(items) else None
        arm = (info.get("experiment") or {}).get("arm", "standard")
        if targets is not None and slots:
            samples[arm].append((slots, slate_reward, targets.get(key)))
        metrics["reward"] = slate_reward
        metrics["no_visible_card"] = (
            int(not any(x["visible"] for x in data)) if data else None
        )
        metrics["no_outcome_on_observed_feed"] = (
            int(not any(x["label"] for x in data))
            if slate_reward is not None and weight > 0
            else None
        )
        metrics["positive_outcomes"] = (
            sum(bool(x["label"]) for x in data)
            if weight > 0 and slate_reward is not None
            else None
        )
        metrics["serendipity"] = (
            sum(x["discovery_success"] or 0 for x in data) / limit
            if (
                info["history_complete"]
                and info["interest_weights"]
                and slate_reward is not None
                and weight > 0
            )
            else None
        )
        metrics["discovery_success"] = avg(x["discovery_success"] for x in data)
        metrics["observed_objective_rate"] = avg(x["label"] for x in data)
        metrics["negative_feedback"] = avg(x["negative"] for x in data)
        metrics["first_seen_success"] = avg(x["first_seen_success"] for x in data)
        per_user[u].append(metrics)
        assignments.append(metrics)
        stage = max(k for k in CHECKPOINTS if k <= info["history_size"])
        for name in [
            f"history_{stage}",
            f"arm_{arm}",
            f"vw_{audit['model_version']}",
            f"logistic_{audit['logistic_version']}",
            u.split(":", 1)[0],
        ]:
            segments[name].append(metrics)
        if info["first_feed"]:
            segments["first_feed"].append(metrics)
            cohort = (
                "seeded"
                if info["seeded"]
                else "profile"
                if info["interest_weights"]
                else "anonymous"
            )
            segments["first_" + cohort].append(metrics)
            for k in ks:
                if k <= limit:
                    segments[f"first_feed@{k}"].append(by_k[k][-1])

    if unmatched:
        raise ValueError("input references a legacy or out-of-scope request")
    for u, times in activity.items():
        for day in (1, 7, 30):
            begin = first[u] + day * 86400
            if begin + 86400 <= as_of:
                retention[str(day)].append(
                    any(begin <= v < begin + 86400 for v in times)
                )
    head = set()
    if prior:
        threshold = 0.8 * sum(prior.values())
        total = 0
        for doc, n in sorted(prior.items(), key=lambda x: (-x[1], x[0])):
            head.add(doc)
            total += n
            if total >= threshold:
                break
    users = [
        {
            k: avg(r.get(k) for r in vals)
            for k in ("ndcg", "hit", "gain_over_greedy", "observed_objective_rate")
        }
        for vals in per_user.values()
    ]
    gaps = {}
    for measure in ("ndcg", "hit", "observed_objective_rate", "cluster_coverage"):
        cold = avg(m.get(measure) for m in segments.get("history_0", []))
        warm = avg(
            m.get(measure)
            for n in CHECKPOINTS
            if n >= 10
            for m in segments.get(f"history_{n}", [])
        )
        gaps[measure] = warm - cold if cold is not None and warm is not None else None
    ope = None
    if targets is not None:
        if policy.get("experiment"):
            # Each arm can have a different retrieval policy and support.
            ope = {
                "by_arm": {
                    arm: causal.off_policy(samples[arm])
                    for arm in ("control", "treatment")
                }
            }
        else:
            ope = causal.off_policy(samples["standard"])
    return {
        "scope": scope,
        "warm_minus_cold": gaps,
        "delivery_completed_hours": delivery,
        "trajectories": trajectories.report(),
        "request_retention_by_day": {
            k: {"rate": avg(v), "n": len(v)} for k, v in retention.items()
        },
        "as_of": as_of,
        "since": since,
        "decisions": len(assignments),
        "judged": judged,
        "legacy_skipped": skipped,
        "evidence_all_history": {"events": events, "attribution": counts},
        "requested": summarize(assignments),
        "at_k": {str(k): summarize(v) for k, v in by_k.items()},
        "segments": {k: summarize(v) for k, v in segments.items()},
        "cards": summarize(slots_data),
        "by_position": {str(k): summarize(v) for k, v in by_position.items()},
        "by_exposure": {str(k): summarize(v) for k, v in exposure.items()},
        "actors": {
            "n": len(feeds),
            "macro": summarize(users),
            "no_hit_rate": avg(r["hit"] == 0 for r in users if r["hit"] is not None),
            "below_greedy_rate": avg(
                r["gain_over_greedy"] < 0
                for r in users
                if r["gain_over_greedy"] is not None
            ),
            "unique_visible": distribution([len(x) for x in feeds.values()]),
            "unique_clusters": distribution([len(x) for x in actor_groups.values()]),
            "discovery_eligible": len(opportunities),
            "successful_discoveries_per_eligible_user": avg(
                discoveries[u] for u in opportunities
            ),
            "inter_user_overlap": inter_user_overlap(feeds.values()),
            "time_to_first_attributed_outcome_s": distribution(
                [t - first[u] for u, t in first_outcome.items()]
            ),
            "return_within_observation_period": avg(last[u] > first[u] for u in first),
        },
        "inventory": {
            "long_tail_visible_share": ratio(
                sum(v for d, v in views.items() if d not in head), sum(views.values())
            )
            if prior
            else None,
            "visible": catalog(all_docs, views),
            "returned": catalog(all_docs, returns),
            "cluster_visibility": catalog(all_groups, groups),
            "time_to_first_visible_in_period_s": distribution(list(delays.values())),
        },
        "timing_ms": {name: distribution(v) for name, v in timing.items()},
        "propensity": distribution(probabilities),
        "ope": ope,
        "experiment": causal.trial(db, scope, policy, trial_rows, as_of, margin),
        "prediction": models.score(db, scope, as_of, train_end),
    }
