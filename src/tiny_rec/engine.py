"""Application-scoped catalog, decisions and reversible, bounded feedback."""

import json
import math
import secrets
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from threading import RLock

import numpy as np

from . import feed, learning, ranking, retrieval, rollout, routing, vectors
from .store import digest, packed

EVIDENCE_WINDOW = 24 * 3600
DECISION_TTL = 24 * 3600


class Failure(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


def actor_key(actor):
    return actor["kind"] + ":" + actor["id"]


def get_policy(db, app, surface, revision=None):
    sql = "SELECT body FROM policies WHERE app=? AND surface=?"
    args = (app, surface)
    if revision is not None:
        sql += " AND revision=?"
        args += (revision,)
    row = db.execute(sql + " ORDER BY revision DESC LIMIT 1", args).fetchone()
    if row:
        return json.loads(row[0])
    if (
        revision is not None
        and db.execute(
            "SELECT 1 FROM policies WHERE app=? AND surface=? LIMIT 1", args[:2]
        ).fetchone()
    ):
        raise Failure(
            409, "unknown_policy_revision", "This policy revision is unavailable."
        )
    raise Failure(404, "unknown_surface", "This surface has no published policy.")


def same_revision(previous, revision, fingerprint):
    if previous is None or revision > previous["revision"]:
        return False
    if revision == previous["revision"] and fingerprint == previous["fingerprint"]:
        return True
    raise Failure(
        409, "revision_conflict", "This revision is stale or has conflicting content."
    )


def write_policy(db, app, surface, body):
    actions = body["actions"]
    if "objective" in body and body["objective"]["action"] not in actions:
        raise Failure(
            400,
            "unknown_objective",
            "Map the objective action before activating this policy.",
        )
    objective = body.get("objective", {})
    if (
        objective.get("positive_weight_only")
        and actions[objective["action"]]["kind"] != "state"
    ):
        raise Failure(
            400,
            "invalid_objective",
            "Only state objectives can filter by positive weight.",
        )
    if (
        sum(rule["boost"] for rule in body.get("context_matches", {}).values())
        > 1 + 1e-12
    ):
        raise Failure(
            400, "boost_budget", "The sum of context boosts must be at most one."
        )
    if "experiment" in body and (
        "objective" not in body or not actions[body["objective"]["action"]]["weight"]
    ):
        raise Failure(
            400,
            "invalid_experiment",
            "An experiment requires a nonzero weighted objective.",
        )
    settings = body.get("feed", {})
    try:
        mass = sum(float(w) for w in settings.get("space_weights", {}).values())
        if not np.isfinite(mass):
            raise ValueError
    except (OverflowError, ValueError):
        raise Failure(400, "invalid_feed", "Supply finite positive weights.") from None
    if settings.get("strict") and not settings.get("diverse", True):
        raise Failure(400, "invalid_feed", "Strict mode requires diversity.")
    raw = packed(body)
    row = db.execute(
        "SELECT revision,body AS fingerprint FROM policies WHERE app=? AND surface=? ORDER BY revision DESC LIMIT 1",
        (app, surface),
    ).fetchone()
    if not same_revision(row, body["revision"], raw):
        if row:
            rollout.freeze(db, (app, surface, row["revision"]), "policy_changed")
        routing.register(db, app, surface, body, new=row is None)
        db.execute(
            "INSERT INTO policies VALUES (?,?,?,?)",
            (app, surface, body["revision"], raw),
        )
    return {"revision": body["revision"]}


def _compress_positives(
    db, app, actor, now, catalog, pos_weights, space_weights, recent_keep=6, max_medoids=10
):
    """Two-timescale positive history: recent exact items + recency-decayed medoids."""
    if len(pos_weights) <= recent_keep:
        return pos_weights
    last_at = dict(
        db.execute(
            """SELECT document_id, MAX(occurred) FROM events
               WHERE app=? AND actor=? AND effective=1 AND occurred<=? AND received<=?
               AND json_extract(body,'$.action')!='$visible'
               GROUP BY document_id""",
            (app, actor, now, now),
        )
    )
    half_life = 7 * 86400.0
    anchor = min(now, max((last_at.get(k) or now) for k in pos_weights))
    ordered = sorted(
        pos_weights.items(),
        key=lambda kv: (-(last_at.get(kv[0]) or 0.0), -kv[1], kv[0]),
    )
    kept = {}
    older = []
    for doc_id, w in ordered:
        age = max(0.0, anchor - (last_at.get(doc_id) or anchor))
        if len(kept) < recent_keep and age <= EVIDENCE_WINDOW:
            kept[doc_id] = w
        else:
            older.append((doc_id, w))
    if not older:
        return kept
    clusters: list[list[tuple[str, float]]] = []
    reps: list[dict] = []
    for doc_id, w in older:
        age = max(0.0, anchor - (last_at.get(doc_id) or anchor))
        decayed = w * (
            1.0
            if age <= EVIDENCE_WINDOW
            else (0.35 + 0.65 * math.exp(-(age - EVIDENCE_WINDOW) / half_life))
        )
        center = catalog[doc_id]["center"]
        best_idx, best_sim = -1, -1.0
        for idx, rep in enumerate(reps):
            sim = vectors.similarity(center, rep, space_weights)
            if sim is not None and sim > best_sim:
                best_idx, best_sim = idx, sim
        if best_sim >= 0.85:
            clusters[best_idx].append((doc_id, decayed))
        elif len(clusters) < max_medoids:
            clusters.append([(doc_id, decayed)])
            reps.append(center)
        elif best_idx >= 0:
            clusters[best_idx].append((doc_id, decayed))
    for group in clusters:
        if len(group) == 1:
            kept[group[0][0]] = group[0][1]
            continue
        # Pick true medoid among top-8 recent/strong members in cluster to stay O(1).
        probe = group[:8]
        best_doc = max(
            probe,
            key=lambda item: sum(
                vectors.similarity(
                    catalog[item[0]]["center"],
                    catalog[other[0]]["center"],
                    space_weights,
                )
                or 0.0
                for other in probe
            ),
        )[0]
        kept[best_doc] = max(w for _, w in group)
    return kept
def profile_revision(db, app, actor):
    row = db.execute(
        "SELECT revision FROM profiles WHERE app=? AND actor=?", (app, actor)
    ).fetchone()
    return row[0] if row else 0


def profile(db, app, actor, surface, policy, now):
    """Compute one contribution per document. Preserve underlying evidence on undo."""
    args = (app, actor)
    weights, hidden = {}, set()
    rows = db.execute(
        "SELECT * FROM evidence WHERE app=? AND actor=? AND surface=? AND origin>? ORDER BY origin,action",
        (*args, surface, now - EVIDENCE_WINDOW),
    ).fetchall()
    candidates = {}
    for row in rows:
        doc = row["document_id"]
        weights[doc] = weights.get(doc, 0.0) + row["weight"]
        if row["visit_id"] and row["policy_revision"] == policy["revision"]:
            candidates[doc] = row["visit_id"]
    active_version = (
        learning.active_version(db, app, surface, policy["revision"])
        if candidates
        else 0
    )
    for doc, visit in candidates.items() if active_version else ():
        score = learning.score_visit(
            db,
            app,
            surface,
            policy["revision"],
            actor,
            doc,
            visit,
            now,
            version=active_version,
        )
        if score and score.get("probability") is not None:
            weights[doc] = score["contribution"]
    outcomes = db.execute(
        """SELECT document_id,SUM(weight) AS weight FROM occurrences
                             WHERE app=? AND actor=? AND status='confirmed' GROUP BY document_id""",
        args,
    )
    for row in outcomes:
        weights[row["document_id"]] = row["weight"]
    for row in db.execute(
        """SELECT * FROM states WHERE app=? AND actor=? AND value=1
                             ORDER BY abs(weight),weight DESC,key""",
        args,
    ):
        if row["hide"]:
            hidden.add(row["document_id"])
        weights[row["document_id"]] = row["weight"]
    return {doc: min(1.0, max(-1.0, w)) for doc, w in weights.items()}, hidden


def validated(db, app, parts, *, register=False):
    try:
        blocks = vectors.parse(parts)
        vectors.check_spaces(db, app, blocks, register=register)
        return blocks
    except vectors.IncompatibleSpace as exc:
        raise Failure(400, "incompatible_space", str(exc)) from None
    except (ValueError, TypeError, OverflowError, KeyError):
        raise Failure(
            400,
            "invalid_vector",
            "Supply finite nonzero rows or matching sparse coordinates and weights.",
        ) from None


@dataclass(frozen=True)
class Catalog:
    generation: int
    docs: dict
    indexes: dict
    spaces: dict
    public: frozenset[str]
    public_docs: list
    public_digest: str


class Engine:
    def __init__(self):
        self.cache = {}
        self.groups = {}
        self.lock = RLock()

    def document(self, db, app, doc, revision, body, now=None):
        old = db.execute(
            "SELECT revision,fingerprint FROM documents WHERE app=? AND id=?",
            (app, doc),
        ).fetchone()
        fingerprint = digest(body)
        if same_revision(old, revision, fingerprint):
            return {"revision": revision}
        blob, layout, attributes = None, None, None
        if body:
            # The host owns the original parts. The fingerprint still covers
            # the entire write, including the unnormalized inputs.
            attributes = packed(
                {k: body[k] for k in ("visibility", "metadata") if k in body}
            )
            parts = body["parts"]
            if any(isinstance(p, dict) and "text" in p for p in parts):
                raise Failure(
                    400,
                    "vectors_required",
                    "Encode text in the host and publish vector parts at a higher revision.",
                )
            blob, layout = vectors.encode(validated(db, app, parts, register=True))
            db.execute(
                "INSERT OR IGNORE INTO published VALUES (?,?,?)",
                (app, doc, time.time() if now is None else now),
            )
        db.execute(
            """INSERT OR REPLACE INTO documents (app,id,revision,fingerprint,body,vectors,length,vector_layout) VALUES (?,?,?,?,?,?,?,?)""",
            (
                app,
                doc,
                revision,
                fingerprint,
                attributes,
                blob,
                0,
                layout,
            ),
        )
        db.execute(
            """INSERT INTO catalogs VALUES (?,1) ON CONFLICT(app)
                      DO UPDATE SET generation=generation+1""",
            (app,),
        )
        return {"revision": revision}

    def catalog(self, db, app):
        row = db.execute(
            "SELECT generation FROM catalogs WHERE app=?", (app,)
        ).fetchone()
        generation = row[0] if row else 0
        with self.lock:
            cached = self.cache.get(app)
            if cached and cached.generation == generation:
                return cached
            docs: dict[str, dict] = {}
            spaces = {}
            for r in db.execute(
                """SELECT d.*,p.created AS published FROM documents d LEFT JOIN published p USING(app,id)
                    WHERE d.app=? AND d.body IS NOT NULL ORDER BY d.id""",
                (app,),
            ):
                body = json.loads(r["body"])
                blocks = vectors.decode(r["vectors"], r["vector_layout"])
                for space, block in blocks.items():
                    spaces[space] = (block.kind, block.width)
                docs[r["id"]] = {
                    "id": r["id"],
                    "revision": r["revision"],
                    "visibility": body.get("visibility", "restricted"),
                    "metadata": body.get("metadata", {}),
                    "length": r["length"],
                    "published": r["published"],
                    "blocks": blocks,
                    "center": {
                        space: vectors.center(block) for space, block in blocks.items()
                    },
                }
            indexes = retrieval.build_indexes(docs, spaces)
            public_docs = [d for d in docs.values() if d["visibility"] == "public"]
            ids = [d["id"] for d in public_docs]
            self.cache[app] = Catalog(
                generation,
                docs,
                indexes,
                spaces,
                frozenset(ids),
                public_docs,
                digest(ids),
            )
            return self.cache[app]

    def recommend(self, db, app, body, now):
        started = time.perf_counter()
        actor, surface = actor_key(body["actor"]), body["surface"]
        policy = get_policy(db, app, surface)
        prev = db.execute(
            "SELECT * FROM decisions WHERE app=? AND request_id=?",
            (app, body["request_id"]),
        ).fetchone()
        fp = digest(body)
        if prev and prev["fingerprint"] != fp:
            raise Failure(
                409, "idempotency_conflict", "Use a new request ID for changed inputs."
            )
        rev = profile_revision(db, app, actor)
        if rev < body.get("min_profile_revision", 0):
            raise Failure(
                503,
                "profile_watermark_unavailable",
                "The requested profile revision is not available.",
            )
        snapshot = self.catalog(db, app)
        generation, catalog, public = (
            snapshot.generation,
            snapshot.docs,
            snapshot.public,
        )
        weights, hidden = profile(db, app, actor, surface, policy, now)
        scope = body["eligibility"]
        allowed = (
            public
            if scope["mode"] == "public"
            else set(scope["document_ids"]).intersection(catalog)
        )
        eligible = allowed - hidden if hidden else allowed
        if prev:
            old = json.loads(prev["response"])
            valid = now < prev["created"] + DECISION_TTL and all(
                i["document_id"] in eligible
                and catalog[i["document_id"]]["revision"] == i["document_revision"]
                for i in old["items"]
            )
            if valid:
                return old
            raise Failure(
                409,
                "decision_superseded",
                "This decision expired or a selected item changed eligibility or revision.",
            )
        # Never write per-actor history into the shared catalog cache.
        # Catalog iteration is already in stable document ID order.
        docs = (
            snapshot.public_docs
            if eligible is public
            else [d for k, d in catalog.items() if k in eligible]
            if len(eligible) * 5 >= len(catalog)
            else [catalog[k] for k in sorted(eligible)]
        )
        options = feed.Settings(**policy.get("feed", {}))
        exp = feed.experiment(policy, app, actor, surface)
        control = exp["control"] if exp and exp["arm"] == "control" else None
        # A public topic card may seed a feed even when the host only wants to
        # display articles. Restricted source vectors require current authorization.
        # Hidden items stay out of eligible displays while keeping signed affinity.
        source_ids = public if allowed is public else (allowed | public)
        interests = defaultdict(list)

        def add(blocks, weight, centers=None):
            for space, block in blocks.items():
                if options.space_weights and space not in options.space_weights:
                    continue
                rows = (
                    [centers[space]]
                    if centers is not None and block.kind == "dense"
                    else block.rows
                )
                interests[space].extend((row, weight) for row in rows)

        pos_sources = {
            k: w for k, w in weights.items() if w > 0 and k in source_ids
        }
        if len(pos_sources) > 6:
            compress_weights = options.space_weights
            if not compress_weights and routing.dense_default(
                db, app, surface, policy.get("feed", {})
            ):
                compress_weights = {
                    s: 1.0 for s, (kind, _) in snapshot.spaces.items() if kind == "dense"
                } or None
            pos_sources = _compress_positives(
                db, app, actor, now, catalog, pos_sources, compress_weights
            )
            effective_weights = {
                **{k: w for k, w in weights.items() if w <= 0},
                **pos_sources,
            }
        else:
            effective_weights = weights
        for k, weight in sorted(pos_sources.items()):
            add(catalog[k]["blocks"], weight)
        for k, weight in sorted(weights.items()):
            if weight < 0 and k in source_ids:
                add(catalog[k]["blocks"], weight)
        seed_ids = set(body.get("seed_document_ids", [])) & source_ids
        for k in sorted(seed_ids):
            add(catalog[k]["blocks"], 1.0, catalog[k]["center"])
        temporary = validated(db, app, body.get("seed_vectors", []))
        add(temporary, 1.0)
        scope_key = (app, surface, policy["revision"])
        options, strategy = routing.resolve(
            db,
            app,
            surface,
            policy.get("feed", {}),
            options,
            interests,
            docs,
            snapshot.spaces,
        )
        all_refs = interests
        if options.space_weights:
            interests = {
                s: v for s, v in all_refs.items() if s in options.space_weights
            }
        key, groups = feed.inventory(
            db,
            app,
            docs,
            generation,
            options,
            self.groups,
            snapshot.public_digest if eligible is public else None,
        )
        queries = [
            {space: vectors.center(vectors.Block(block.kind, [row]))}
            for space, block in temporary.items()
            if space in interests
            for row in block.rows
        ]
        info, selection, past = feed.prepare(
            db,
            app,
            actor,
            surface,
            now,
            catalog,
            docs,
            groups,
            source_ids,
            effective_weights,
            seed_ids,
            options,
            control,
            queries,
        )
        info.update(
            strategy=strategy,
            inventory=key,
            catalog_generation=generation,
            requested=body["limit"],
            history_complete=body.get("history_complete", False),
            experiment=exp,
            eligibility_mode=scope["mode"],
        )
        if control == "popular":
            counts = dict(
                db.execute(
                    """SELECT document_id,COUNT(DISTINCT token) FROM events
                WHERE app=? AND surface=? AND effective=1 AND occurred<=? AND received<=?
                AND json_extract(body,'$.action')='$visible' GROUP BY document_id""",
                    (app, surface, now, now),
                )
            )
            docs = [dict(d, popularity=counts.get(d["id"], 0)) for d in docs]
        seed = int(digest([app, actor, body["request_id"]])[:8], 16)
        prepared = time.perf_counter()

        def draw(active):
            meta = json.loads(active["diagnostics"]) if active else {}
            model = meta.get("signals")
            expanded = None
            if meta.get("automatic") and model:
                expanded = {
                    s: refs for s, refs in all_refs.items() if s in model["spaces"]
                }
            return ranking.rank(
                docs,
                interests,
                [],
                body.get("context", {}),
                policy.get("context_matches", {}),
                body["limit"],
                seed,
                model=active["model"] if active else None,
                decision=selection,
                past=past,
                indexes=snapshot.indexes,
                feature_version=meta.get("feature_version", 1)
                if active
                else ranking.FEATURE_VERSION,
                signal_model=model,
                actor=actor,
                adaptive_refs=expanded,
            )

        active = None
        try:
            active = rollout.choose(db, scope_key, actor, now, strategy, info)
            selected, audit = draw(active)
        except Exception:
            if not active and not rollout.state(db, scope_key):
                raise
            # Repeat the original draw with the identical seed, without VW.
            selected, audit = draw(None)
            rollout.recover(db, scope_key, info)
            info["model_fallback"] = "scoring_error"
            active = None
        if (
            strategy == "dense"
            and policy.get("objective")
            and db.execute(
                "SELECT 1 FROM adaptive_state WHERE app=? AND surface=? AND policy_revision=? AND frozen=0",
                scope_key,
            ).fetchone()
        ):
            routing.shadow(audit, catalog, all_refs, snapshot.indexes, seed)
        ranked = time.perf_counter()
        audit["feed"] = info
        audit["logistic_version"] = learning.active_version(
            db, app, surface, policy["revision"]
        )
        audit["embedding_spaces"] = {
            space: {"type": kind, "width": width}
            for space, (kind, width) in snapshot.spaces.items()
            if space in audit["retrieval"].get("scored", {})
        }
        audit["query_counts"] = {
            space: len(block.rows) for space, block in temporary.items()
        }
        items = []
        for item in selected:
            token = secrets.token_urlsafe(24)
            doc = item["document_id"]
            items.append(dict(item, impression_token=token))
            db.execute(
                "INSERT INTO impressions VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    token,
                    app,
                    body["request_id"],
                    actor,
                    surface,
                    policy["revision"],
                    doc,
                    packed(body.get("context", {})),
                    catalog[doc]["length"],
                ),
            )
        response = {
            "decision_id": secrets.token_urlsafe(18),
            "policy_revision": policy["revision"],
            "profile_revision": rev,
            "items": items,
        }
        audit["timing_ms"] = {
            "prepare": 1000 * (prepared - started),
            "rank": 1000 * (ranked - prepared),
            "before_decision_write": 1000 * (time.perf_counter() - started),
        }
        db.execute(
            "INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                app,
                body["request_id"],
                actor,
                surface,
                policy["revision"],
                now,
                fp,
                packed(response),
                packed(audit),
                active["version"] if active else 0,
            ),
        )
        return response


def _preference(db, identity, event, mapping):
    app, actor, _, doc = identity
    val, rev = event.get("value"), event.get("state_revision")
    if type(val) is not bool or rev is None:
        return "rejected", "invalid_state", False
    key = mapping["key"]
    old = db.execute(
        "SELECT * FROM states WHERE app=? AND actor=? AND document_id=? AND key=?",
        (app, actor, doc, key),
    ).fetchone()
    if old and rev <= old["revision"]:
        if rev == old["revision"] and bool(old["value"]) != val:
            return "rejected", "state_revision_conflict", False
        return "ignored", "state_already_superseded", False
    db.execute(
        "INSERT OR REPLACE INTO states VALUES (?,?,?,?,?,?,?,?)",
        (
            app,
            actor,
            doc,
            key,
            rev,
            val,
            mapping["weight"],
            mapping.get("control") == "hide",
        ),
    )
    return "accepted", None, True


def _outcome(db, identity, event, mapping, scopes):
    app, actor, _, doc = identity
    if "outcomes" not in scopes:
        return "rejected", "untrusted_outcome", False
    occ, rev, status = (
        event.get(k) for k in ("occurrence_id", "occurrence_revision", "status")
    )
    if not occ or not rev or not status:
        return "rejected", "invalid_outcome", False
    key = (app, event["action"], occ)
    old = db.execute(
        "SELECT * FROM occurrences WHERE app=? AND action=? AND id=?", key
    ).fetchone()
    if old:
        if old["actor"] != actor or old["document_id"] != doc:
            return "rejected", "occurrence_binding_conflict", False
        if rev <= old["revision"]:
            if rev == old["revision"] and status != old["status"]:
                return "rejected", "occurrence_revision_conflict", False
            return "ignored", "occurrence_already_superseded", False
    db.execute(
        "INSERT OR REPLACE INTO occurrences VALUES (?,?,?,?,?,?,?,?)",
        (*key, actor, doc, rev, status, mapping["weight"]),
    )
    return "accepted", None, True


def _observe(db, identity, event, mapping, revision, occurred):
    action = event["action"]
    key = (*identity, action)
    fraction = 1.0
    if mapping["reducer"] == "maximum":
        val = event.get("value")
        if type(val) not in (int, float) or val < 0:
            return "rejected", "invalid_observation", False
        fraction = min(val / mapping["saturates_at"], 1.0)
    row = db.execute(
        """SELECT * FROM evidence WHERE app=? AND actor=? AND surface=?
                        AND document_id=? AND action=?""",
        key,
    ).fetchone()
    origin = occurred
    if row:
        if occurred < row["origin"]:
            return "accepted", None, False
        if occurred < row["origin"] + EVIDENCE_WINDOW:
            if fraction <= row["peak"]:
                return "accepted", None, False
            origin = row["origin"]
    visit = event.get("visit_id") or event.get("impression_token")
    db.execute(
        "INSERT OR REPLACE INTO evidence VALUES (?,?,?,?,?,?,?,?,?,?)",
        (*key, origin, fraction, mapping["weight"] * fraction, visit, revision),
    )
    return "accepted", None, True


def ingest(db, app, body, scopes, now):
    surface, rev = body["surface"], body["policy_revision"]
    policy = get_policy(db, app, surface, rev)
    actor = actor_key(body["actor"])
    results = []
    for event in body["events"]:
        eid, action, doc = event["event_id"], event["action"], event["document_id"]
        result = {"event_id": eid}
        results.append(result)
        fp = digest([actor, surface, rev, body.get("session_id"), event])
        old = db.execute(
            "SELECT fingerprint FROM events WHERE app=? AND event_id=?", (app, eid)
        ).fetchone()
        if old:
            if old[0] == fp:
                result["status"] = "duplicate"
            else:
                result.update(status="rejected", code="event_id_conflict")
            continue
        occurred = datetime.fromisoformat(event["occurred_at"].upper()).timestamp()
        token = event.get("impression_token")
        impression = None
        if token:
            impression = db.execute(
                """SELECT i.context, i.doc_length FROM impressions i
                   JOIN decisions d USING(app,request_id)
                   WHERE token=? AND i.app=? AND i.actor=? AND i.surface=?
                   AND i.policy_revision=? AND i.document_id=? AND d.created<=?""",
                (token, app, actor, surface, rev, doc, occurred),
            ).fetchone()
            if not impression:
                result.update(status="rejected", code="invalid_attribution")
                continue
        current = db.execute(
            "SELECT length FROM documents WHERE app=? AND id=? AND body IS NOT NULL",
            (app, doc),
        ).fetchone()
        if current is None and not impression:
            result.update(status="rejected", code="unknown_document")
            continue
        if occurred > now + 1:
            result.update(status="rejected", code="future_event")
            continue
        mapping = policy["actions"].get(action)
        identity = (app, actor, surface, doc)
        if action == "$visible":
            status, code, changed = "accepted", None, False
        elif not mapping:
            status, code, changed = "ignored", "unknown_action", False
        elif mapping["kind"] == "state":
            status, code, changed = _preference(db, identity, event, mapping)
        elif mapping["kind"] == "outcome":
            status, code, changed = _outcome(db, identity, event, mapping, scopes)
        else:
            status, code, changed = _observe(
                db, identity, event, mapping, rev, occurred
            )
        result["status"] = status
        if code:
            result["code"] = code
        if status != "rejected":
            db.execute(
                "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    app,
                    actor,
                    surface,
                    rev,
                    eid,
                    doc,
                    occurred,
                    now,
                    packed(event),
                    impression["context"] if impression else "{}",
                    impression["doc_length"] if impression else current[0],
                    int(status == "accepted"),
                    fp,
                    token,
                ),
            )
        if changed:
            db.execute(
                """INSERT INTO profiles VALUES (?,?,1) ON CONFLICT(app,actor)
                          DO UPDATE SET revision=revision+1""",
                (app, actor),
            )
    statuses = Counter((r["status"], r.get("code", "")) for r in results)
    db.executemany(
        """INSERT INTO delivery_counts VALUES (?,?,?,?,?,?,?)
        ON CONFLICT(app,surface,policy_revision,hour,status,code) DO UPDATE SET n=n+excluded.n""",
        [
            (app, surface, rev, int(now // 3600), status, code, n)
            for (status, code), n in statuses.items()
        ],
    )
    return {"profile_revision": profile_revision(db, app, actor), "results": results}
