"""Application-scoped catalog, decisions and reversible, bounded feedback."""

import json
import secrets
from datetime import datetime
from threading import RLock

import numpy as np

from . import learning, ranking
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
    if (
        sum(rule["boost"] for rule in body.get("context_matches", {}).values())
        > 1 + 1e-12
    ):
        raise Failure(
            400, "boost_budget", "The sum of context boosts must be at most one."
        )
    raw = packed(body)
    row = db.execute(
        "SELECT revision,body AS fingerprint FROM policies WHERE app=? AND surface=? ORDER BY revision DESC LIMIT 1",
        (app, surface),
    ).fetchone()
    if not same_revision(row, body["revision"], raw):
        db.execute(
            "INSERT INTO policies VALUES (?,?,?,?)",
            (app, surface, body["revision"], raw),
        )
    return {"revision": body["revision"]}


def profile_revision(db, app, actor):
    row = db.execute(
        "SELECT revision FROM profiles WHERE app=? AND actor=?", (app, actor)
    ).fetchone()
    return row[0] if row else 0


def profile(db, app, actor, surface, policy, now):
    """Compute one contribution per document. Preserve underlying evidence on undo."""
    args = (app, actor)
    trace, hidden = {}, set()
    rows = db.execute(
        "SELECT * FROM evidence WHERE app=? AND actor=? AND surface=? AND origin>? ORDER BY origin,action",
        (*args, surface, now - EVIDENCE_WINDOW),
    ).fetchall()
    candidates = {}
    for row in rows:
        doc = row["document_id"]
        entry = trace.setdefault(doc, {"weight": 0.0, "basis": "observations"})
        entry["weight"] += row["weight"]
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
            trace[doc] = {
                "weight": score["contribution"],
                "basis": "logistic",
                "scorer_probability": score["probability"],
                "cutoff": score["cutoff"],
                "visit_id": visit,
                "version": score["version"],
            }
    outcomes = db.execute(
        """SELECT document_id,SUM(weight) AS weight FROM occurrences
                             WHERE app=? AND actor=? AND status='confirmed' GROUP BY document_id""",
        args,
    )
    for row in outcomes:
        trace[row["document_id"]] = {"weight": row["weight"], "basis": "outcome"}
    for row in db.execute(
        """SELECT * FROM states WHERE app=? AND actor=? AND value=1
                             ORDER BY abs(weight),weight DESC,key""",
        args,
    ):
        if row["hide"]:
            hidden.add(row["document_id"])
        trace[row["document_id"]] = {
            "weight": row["weight"],
            "basis": "explicit",
            "key": row["key"],
        }
    for entry in trace.values():
        entry["weight"] = min(1.0, max(-1.0, entry["weight"]))
    return {doc: item["weight"] for doc, item in trace.items()}, hidden, trace


class Engine:
    def __init__(self, encoder):
        self.encoder = encoder
        self.cache = {}
        self.lock = RLock()

    def document(self, db, app, doc, revision, body):
        old = db.execute(
            "SELECT revision,fingerprint FROM documents WHERE app=? AND id=?",
            (app, doc),
        ).fetchone()
        fingerprint = digest(body)
        if same_revision(old, revision, fingerprint):
            return {"revision": revision}
        vectors, length = None, 0
        if body:
            parts = body["parts"]
            texts = [p["text"] for p in parts if "text" in p]
            length = sum(len(text.split()) for text in texts)
            for part in parts:
                if "vector" in part and (
                    part["space_id"] != self.encoder.space_id
                    or len(part["vector"]) != 384
                ):
                    raise Failure(
                        400,
                        "incompatible_space",
                        "Supply a 384-dimensional vector in the configured encoder space.",
                    )
            try:
                encoded = iter(self.encoder.encode(texts) if texts else ())
            except Exception as exc:
                raise Failure(
                    503,
                    "encoder_unavailable",
                    "Cannot publish this document until encoding succeeds.",
                ) from exc
            matrix = np.array(
                [next(encoded) if "text" in p else p["vector"] for p in parts],
                dtype="<f4",
            )
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            if (
                matrix.shape != (len(parts), 384)
                or not np.isfinite(norms).all()
                or (norms == 0).any()
            ):
                raise Failure(
                    400, "invalid_vector", "All parts require finite, nonzero vectors."
                )
            vectors = (matrix / norms).astype("<f4").tobytes()
        db.execute(
            "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?)",
            (
                app,
                doc,
                revision,
                fingerprint,
                packed(body) if body else None,
                vectors,
                length,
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
            if cached and cached[0] == generation:
                return cached[1]
            docs = {}
            for r in db.execute(
                "SELECT * FROM documents WHERE app=? AND body IS NOT NULL ORDER BY id",
                (app,),
            ):
                body = json.loads(r["body"])
                docs[r["id"]] = {
                    "id": r["id"],
                    "revision": r["revision"],
                    "visibility": body.get("visibility", "restricted"),
                    "metadata": body.get("metadata", {}),
                    "length": r["length"],
                    "vectors": np.frombuffer(r["vectors"], dtype="<f4").reshape(
                        -1, 384
                    ),
                }
            self.cache[app] = (generation, docs)
            return docs

    def recommend(self, db, app, body, now):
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
        catalog = self.catalog(db, app)
        weights, hidden, _ = profile(db, app, actor, surface, policy, now)
        scope = body["eligibility"]
        allowed = (
            {k for k, d in catalog.items() if d["visibility"] == "public"}
            if scope["mode"] == "public"
            else set(scope["document_ids"]).intersection(catalog)
        )
        eligible = allowed - hidden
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
        docs = [catalog[k] for k in sorted(eligible)]
        # A public topic card may seed a feed even when the host only wants to
        # display articles. Restricted source vectors require current authorization.
        source_ids = (
            allowed | {k for k, d in catalog.items() if d["visibility"] == "public"}
        ) - hidden
        interests = [
            (v, weight)
            for k, weight in sorted(weights.items())
            if k in source_ids
            for v in catalog[k]["vectors"]
        ]
        seed_ids = set(body.get("seed_document_ids", [])) & source_ids
        for k in sorted(seed_ids - eligible):
            interests.append((catalog[k]["vectors"].mean(axis=0), 1.0))
        active = db.execute(
            """SELECT a.version,m.model FROM vw_active a JOIN vw_versions m
                    USING(app,surface,policy_revision,version) WHERE app=? AND surface=? AND policy_revision=?""",
            (app, surface, policy["revision"]),
        ).fetchone()
        seed = int(digest([app, actor, body["request_id"]])[:8], 16)
        selected, audit = ranking.rank(
            docs,
            interests,
            [k for k in body.get("seed_document_ids", []) if k in eligible],
            body.get("context", {}),
            policy.get("context_matches", {}),
            body["limit"],
            seed,
            model=active["model"] if active else None,
        )
        audit["logistic_version"] = learning.active_version(
            db, app, surface, policy["revision"]
        )
        audit["embedding_space"] = self.encoder.space_id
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
        occurred = datetime.fromisoformat(event["occurred_at"]).timestamp()
        token = event.get("impression_token")
        impression = (
            db.execute("SELECT * FROM impressions WHERE token=?", (token,)).fetchone()
            if token
            else None
        )
        if token and (
            not impression
            or (
                impression["app"],
                impression["actor"],
                impression["surface"],
                impression["policy_revision"],
                impression["document_id"],
            )
            != (app, actor, surface, rev, doc)
        ):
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
    return {"profile_revision": profile_revision(db, app, actor), "results": results}
