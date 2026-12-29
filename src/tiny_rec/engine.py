"""Application-scoped catalog, decisions and reversible, bounded feedback."""

import json
import math
import secrets
import sys
import time
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache, partial
from heapq import merge
from sqlite3 import Error as SQLiteError
from sqlite3 import Row
from threading import RLock
from typing import Literal
from weakref import WeakKeyDictionary

import numpy as np

from . import feed, graph, learning, ranking, retrieval, rollout, routing, vectors
from .store import Connection, digest, packed

EVIDENCE_WINDOW = 24 * 3600
DECISION_TTL = 24 * 3600
EDGE_TOMBSTONE_TTL = 30 * 86400
MAX_CHANGELOG = 4096
EDGES_CHANGED = "\x00edges"
DELTA_FLOOR = 512
DELTA_RATIO = 0.02
VectorDType = Literal["float16", "float32"]


class Failure(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


def actor_key(actor):
    return actor["kind"] + ":" + actor["id"]


def validate_actor(actor) -> str:
    if (
        not isinstance(actor, Mapping)
        or set(actor) != {"kind", "id"}
        or actor.get("kind") not in ("user", "guest")
        or not isinstance(actor.get("id"), str)
        or not actor["id"]
    ):
        raise Failure(
            400,
            "invalid_request",
            "Actor must specify kind ('user' or 'guest') and a nonempty string id.",
        )
    return actor_key(actor)


def _check_actor_key(app: str, actor: str) -> None:
    if not isinstance(app, str) or not app:
        raise ValueError("app must be a nonempty string")
    kind, sep, raw_id = actor.partition(":") if isinstance(actor, str) else ("", "", "")
    if sep != ":" or kind not in ("user", "guest") or not raw_id:
        raise ValueError("actor must be qualified as 'user:<id>' or 'guest:<id>'")


def _delete_actor(db, app: str, actor: str, *, dry_run: bool = False) -> dict[str, int]:
    """Delete or count all rows for a qualified actor ('user:<id>' or 'guest:<id>')."""
    _check_actor_key(app, actor)

    # Resolve impressions before removing their decisions. Project the actor
    # onto each parent key to probe the full trial and reader primary keys.
    specs = (
        (
            "impressions",
            """WHERE app=? AND request_id IN (
                   SELECT request_id FROM decisions WHERE app=? AND actor=?)""",
            (app, app, actor),
        ),
        ("decisions", "WHERE app=? AND actor=?", (app, actor)),
        ("events", "WHERE app=? AND actor=?", (app, actor)),
        ("states", "WHERE app=? AND actor=?", (app, actor)),
        ("evidence", "WHERE app=? AND actor=?", (app, actor)),
        ("occurrences", "WHERE app=? AND actor=?", (app, actor)),
        ("profiles", "WHERE app=? AND actor=?", (app, actor)),
        (
            "adaptive_actors",
            """WHERE (app,surface,policy_revision,version,actor) IN (
                   SELECT app,surface,policy_revision,version,?
                   FROM adaptive_trials WHERE app=?)""",
            (actor, app),
        ),
        (
            "personal_readers",
            """WHERE (app,surface,policy_revision,version,actor) IN (
                   SELECT app,surface,policy_revision,version,?
                   FROM vw_versions WHERE app=?)""",
            (actor, app),
        ),
    )
    counts: dict[str, int] = {}
    for table, where, params in specs:
        if dry_run:
            counts[table] = db.execute(
                f"SELECT COUNT(*) FROM {table} {where}", params
            ).fetchone()[0]
        else:
            counts[table] = db.execute(f"DELETE FROM {table} {where}", params).rowcount
    if not dry_run and sum(counts.values()) > 0:
        db.execute(
            """INSERT INTO erasures VALUES (?,1) ON CONFLICT(app)
               DO UPDATE SET generation=generation+1""",
            (app,),
        )
    return counts


def delete_profile(db, app: str, actor: Mapping[str, str]) -> dict[str, bool]:
    """Erase all stored state and history for actor within the caller's transaction."""
    key = validate_actor(actor)
    counts = _delete_actor(db, app, key)
    return {"deleted": sum(counts.values()) > 0}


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


def validated(db, app, parts, *, register=False, source_id=None):
    try:
        blocks = vectors.parse(parts, is_seed=not register, source_id=source_id)
        vectors.check_spaces(db, app, blocks, register=register)
        return blocks
    except vectors.IncompatibleSpace as exc:
        raise Failure(400, "incompatible_space", str(exc)) from None
    except vectors.InvalidEdge as exc:
        raise Failure(400, "invalid_edge", str(exc)) from None
    except (ValueError, TypeError, OverflowError, KeyError):
        raise Failure(
            400,
            "invalid_vector",
            "Supply finite nonzero rows or matching sparse coordinates and weights.",
        ) from None


def _trim_change_logs(db, app, generation):
    for table in ("catalog_changes", "graph_changes"):
        db.execute(
            f"DELETE FROM {table} WHERE app=? AND generation<=?",
            (app, generation - MAX_CHANGELOG),
        )


def _catalog_change(db, app, doc, edges=(), now=None):
    generation = db.execute(
        """INSERT INTO catalogs VALUES (?,1) ON CONFLICT(app)
           DO UPDATE SET generation=generation+1 RETURNING generation""",
        (app,),
    ).fetchone()[0]
    db.execute(
        "INSERT OR REPLACE INTO catalog_changes VALUES (?,?,?)",
        (app, generation, doc),
    )
    if edges:
        db.executemany(
            "INSERT INTO graph_changes VALUES (?,?,?,?,?,?)",
            ((app, generation, *key) for key in edges),
        )
    if generation % 256 == 0:
        _trim_change_logs(db, app, generation)
        # Dead rows have already been removed from traversal. Dropping their
        # revision guard requires no graph replay or extra generation.
        cutoff = (time.time() if now is None else float(now)) - EDGE_TOMBSTONE_TTL
        db.execute(
            "DELETE FROM graph_edges WHERE app=? AND alive=0 AND deleted_at<=?",
            (app, cutoff),
        )


_WRITE_EDGES = """INSERT OR REPLACE INTO graph_edges
    (app,space,source_id,relation,target_id,revision,fingerprint,weight,reverse_weight,alive,origin,deleted_at)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"""


def _sync_inline(db, app, doc, revision, graphs):
    """Replace just the document-owned triples. Standalone tombstones also own their key."""
    desired = {
        (space, doc, relation, target): (w, rw)
        for space, block in graphs.items()
        for (relation, target), (w, rw) in block.edges.items()
    }
    removed = []
    for space, relation, target, origin in db.execute(
        "SELECT space,relation,target_id,origin FROM graph_edges WHERE app=? AND source_id=?",
        (app, doc),
    ):
        key = (space, doc, relation, target)
        if origin == "edge":
            desired.pop(key, None)
        elif key not in desired:
            removed.append(key)
    db.executemany(
        """DELETE FROM graph_edges WHERE app=? AND space=? AND source_id=?
           AND relation=? AND target_id=? AND origin='doc'""",
        ((app, *key) for key in removed),
    )
    db.executemany(
        _WRITE_EDGES,
        (
            (app, *key, revision, digest([False, w, rw]), w, rw, 1, "doc", None)
            for key, (w, rw) in desired.items()
        ),
    )
    return [*removed, *desired]


@dataclass(frozen=True, slots=True)
class CatalogSegment:
    n: int
    ids: tuple[str, ...]
    id_to_row: dict[str, int]
    revisions: np.ndarray
    published: np.ndarray
    lengths: np.ndarray
    public_mask: np.ndarray
    public_rows: np.ndarray
    metadata_blobs: tuple[bytes | None, ...]
    cluster_vocab: tuple[str, ...]
    cluster_codes: np.ndarray
    tag_postings: dict[tuple[str, str], np.ndarray]
    graph_rows: dict[str, np.ndarray]
    spaces: dict[str, tuple[str, int]]
    indexes: dict[str, retrieval.Index]
    vector_dtype: VectorDType
    space_has_public: frozenset[str] = field(init=False)
    public_counts: dict[str, int] = field(init=False)
    public_tagged: bool = field(init=False)

    def __post_init__(self):
        # Counts let a delta remove the last public member of a space without
        # rescanning all the remaining documents.
        counts = {
            space: len(self.public_rows)
            if index.doc_rows is None
            else int(np.count_nonzero(self.public_mask[index.doc_rows]))
            for space, index in self.indexes.items()
        }
        object.__setattr__(self, "public_counts", counts)
        object.__setattr__(
            self,
            "public_tagged",
            bool(self.cluster_vocab)
            and not np.any(self.public_mask & (self.cluster_codes < 0)),
        )
        object.__setattr__(
            self, "space_has_public", frozenset(s for s in counts if counts[s])
        )


@lru_cache(maxsize=4096)
def _decode_meta(raw: bytes) -> dict:
    return json.loads(raw)


class _DocSpaces(Mapping):
    __slots__ = ("_graphs", "_row", "_segment")

    def __init__(self, segment, row, graphs=None):
        self._segment = segment
        self._row = row
        self._graphs = graphs or None

    def __iter__(self):
        for space, index in self._segment.indexes.items():
            if index.has_doc_row(self._row):
                yield space
        if self._graphs:
            for space in self._graphs:
                if space in self:
                    yield space

    def __len__(self):
        return sum(1 for _ in self)

    def __contains__(self, space):
        if self._graphs and space in self._graphs:
            return self._graphs[space].vertex(self._segment.ids[self._row]) is not None
        index = self._segment.indexes.get(space)
        return index is not None and index.has_doc_row(self._row)

    def __eq__(self, other):
        if (
            type(self) is type(other)
            and self._segment is other._segment
            and self._graphs is other._graphs
            and self._row == other._row
        ):
            return True
        return super().__eq__(other)

    def _lookup(self, space):
        if self._graphs and space in self._graphs:
            index = self._graphs[space]
            code = index.vertex(self._segment.ids[self._row])
            if code is None:
                raise KeyError(space)
            return index, code
        index = self._segment.indexes[space]
        pos = index.pos_of(self._row)
        if pos < 0:
            raise KeyError(space)
        return index, pos


class DocBlocksView(_DocSpaces):
    __slots__ = ()

    def __getitem__(self, space):
        index, pos = self._lookup(space)
        return index.get_block(pos)


class DocCentersView(_DocSpaces):
    __slots__ = ("_centers",)

    def __getitem__(self, space):
        if self._graphs and space in self._graphs:
            # Pairwise shortlist comparisons reuse this view across slots.
            # Never retain per-document dictionaries on the catalog itself.
            if not hasattr(self, "_centers"):
                self._centers = {}
            if space not in self._centers:
                index, pos = self._lookup(space)
                self._centers[space] = index.get_center(pos)
            return self._centers[space]
        index, pos = self._lookup(space)
        return index.get_center(pos)


class DocView(Mapping):
    __slots__ = ("_extra", "_graphs", "_row", "_segment")
    _keys = (
        "id",
        "revision",
        "visibility",
        "metadata",
        "length",
        "published",
        "blocks",
        "center",
    )

    def __init__(self, segment, row, extra=None, graphs=None):
        self._segment = segment
        self._row = row
        self._extra = extra
        self._graphs = graphs or None

    def __iter__(self):
        yield from self._keys
        if self._extra:
            yield from self._extra

    def __len__(self):
        return len(self._keys) + (len(self._extra) if self._extra else 0)

    def __contains__(self, key):
        return key in self._keys or (self._extra is not None and key in self._extra)

    def __eq__(self, other):
        # Comparing reconstructed NumPy rows through Mapping.__eq__ is ambiguous.
        if isinstance(other, DocView):
            return (
                self._segment is other._segment
                and self._graphs is other._graphs
                and self._row == other._row
                and self._extra == other._extra
            )
        return super().__eq__(other)

    def __getitem__(self, key):
        seg, row = self._segment, self._row
        if key == "id":
            return seg.ids[row]
        if key == "revision":
            return int(seg.revisions[row])
        if key == "visibility":
            return "public" if seg.public_mask[row] else "restricted"
        if key == "metadata":
            raw = seg.metadata_blobs[row]
            # The decoder cache is shared across documents and apps.
            return {} if raw is None else deepcopy(_decode_meta(raw))
        if key == "length":
            return int(seg.lengths[row])
        if key == "published":
            value = float(seg.published[row])
            return None if math.isnan(value) else value
        if key == "blocks":
            return DocBlocksView(seg, row, self._graphs)
        if key == "center":
            return DocCentersView(seg, row, self._graphs)
        if self._extra is not None:
            return self._extra[key]
        raise KeyError(key)


class CatalogDocsMapping(Mapping):
    __slots__ = ("_catalog",)

    def __init__(self, catalog):
        self._catalog = catalog

    def __len__(self):
        c = self._catalog
        return c.base.n - len(c.masked) + (c.delta.n if c.delta else 0)

    def __iter__(self):
        c = self._catalog
        ids = iter(c.base.ids)
        if len(c.masked):
            ids = (key for row, key in enumerate(c.base.ids) if c.base_alive[row])
        return merge(ids, c.delta.ids) if c.delta else ids

    def __contains__(self, key):
        return self._catalog.lookup(key) is not None

    def __getitem__(self, key):
        pair = self._catalog.lookup(key)
        if pair is None:
            raise KeyError(key)
        return DocView(*pair, graphs=self._catalog.graphs)


class CatalogDocSequence(Sequence):
    __slots__ = ("_popularity", "_rows", "_segment")

    def __init__(self, segment, rows, popularity=None):
        self._segment = segment
        self._rows = rows
        self._popularity = popularity

    def __len__(self):
        return len(self._rows)

    @property
    def is_public_full(self):
        return self._rows is self._segment.public_rows

    def present_spaces(self, candidate_spaces):
        """Return only spaces with at least one eligible document."""
        if not len(self):
            return set()
        seg = self._segment
        if self.is_public_full:
            return set(candidate_spaces).intersection(seg.space_has_public)
        result = set()
        for space in candidate_spaces:
            index = seg.indexes.get(space)
            if index is None:
                continue
            if index.kind == "graph":
                if retrieval._graph_matches_all(self, index) or len(
                    index.matching(self._rows)
                ):
                    result.add(space)
            elif isinstance(index, retrieval.CompositeSpaceIndex):
                # Stop at the first hit and bound the temporary position arrays
                # even if only a late delta row contains the space.
                for start in range(0, len(self), retrieval.TILE):
                    rows = self._rows[start : start + retrieval.TILE]
                    if next(index.groups(rows), None) is not None:
                        result.add(space)
                        break
            elif index.doc_rows is None or np.any(index.doc_to_pos[self._rows] >= 0):
                result.add(space)
        return result

    def _find_rows(self, codes):
        """Locate physical rows in this eligible sequence, including sliced views."""
        rows = self._rows
        if not len(rows) or not len(codes):
            return np.empty(0, dtype=np.intp)
        seg = self._segment
        base, delta = (seg.base, seg.delta) if isinstance(seg, Catalog) else (seg, None)
        if delta is None and self.is_public_full and len(rows) == base.n:
            return codes
        width = base.n + (delta.n if delta else 0)
        # A single inverse wins for broad postings, especially when the merge
        # would require ID comparisons instead of integer searchsorted.
        if len(codes) * (128 if delta else 32) >= width:
            # Negative delta codes index the tail, disjoint from the base.
            inverse = np.full(width, -1, dtype=np.int32)
            inverse[rows] = np.arange(len(rows), dtype=np.int32)
            pos = inverse[codes]
            return pos[pos >= 0]
        reverse = rows.strides[0] < 0
        if reverse:
            rows = rows[::-1]
        if delta is None:
            pos = np.searchsorted(rows, codes)
        else:
            # Merged row codes have opposite signs and are ordered by ID.
            # Sparse hits can be located without walking the entire sequence.
            def doc_id(code):
                part, row = seg.resolve(int(code))
                return part.ids[row]

            pos = np.fromiter(
                (bisect_left(rows, doc_id(code), key=doc_id) for code in codes),
                np.intp,
                len(codes),
            )
        valid = pos < len(rows)
        pos = pos[valid]
        pos = pos[rows[pos] == codes[valid]]
        return len(rows) - 1 - pos if reverse else pos

    def positions(self, ids):
        """Resolve document IDs in input order, skipping absent or excluded IDs."""
        seg = self._segment
        if isinstance(seg, Catalog):
            codes = (
                pair[1] if pair[0] is seg.base else ~pair[1]
                for key in ids
                if (pair := seg.lookup(key)) is not None
            )
        else:
            codes = (row for key in ids if (row := seg.id_to_row.get(key)) is not None)
        return self._find_rows(np.fromiter(codes, dtype=np.int32))

    def tag_positions(self, field, label):
        """Intersect a string tag's postings with this view's eligible rows."""
        key = field, label
        seg = self._segment
        if isinstance(seg, Catalog):
            base = seg.base.tag_postings.get(key)
            delta = seg.delta.tag_postings.get(key) if seg.delta is not None else None
            if delta is not None:
                codes = ~delta if base is None else np.concatenate((base, ~delta))
                return np.sort(self._find_rows(codes))
        else:
            base = seg.tag_postings.get(key)
        if base is None:
            return np.empty(0, dtype=np.intp)
        pos = self._find_rows(base)
        return pos[::-1] if self._rows.strides[0] < 0 else pos

    def __getitem__(self, index):
        if isinstance(index, slice):
            return CatalogDocSequence(
                self._segment, self._rows[index], self._popularity
            )
        row = int(self._rows[index])
        seg = self._segment
        graphs = None
        if isinstance(seg, Catalog):
            graphs = seg.graphs
            seg, row = seg.resolve(row)
        extra = None
        if self._popularity is not None:
            extra = {"popularity": self._popularity.get(seg.ids[row], 0)}
        return DocView(seg, row, extra, graphs)


class PublicSetView(AbstractSet):
    __slots__ = ("_catalog", "_extra")

    def __init__(self, catalog, extra=()):
        self._catalog = catalog
        self._extra = extra

    def __len__(self):
        return len(self._catalog.public_rows) + len(self._extra)

    def __contains__(self, key):
        if key in self._extra:
            return True
        pair = self._catalog.lookup(key)
        return pair is not None and bool(pair[0].public_mask[pair[1]])

    def __iter__(self):
        for code in self._catalog.public_rows:
            seg, row = self._catalog.resolve(int(code))
            yield seg.ids[row]
        yield from self._extra

    def with_sources(self, allowed):
        """Authorize allowlisted seeds without materializing the entire public set."""
        return PublicSetView(self._catalog, {key for key in allowed if key not in self})

    @classmethod
    def _from_iterable(cls, it):
        return frozenset(it)


def _merged_rows(base, masked, delta, *, public=False):
    """Encode base rows as-is and delta rows by bitwise complement.

    Bisect the existing tuple of IDs. Only the changed IDs need string
    comparisons, and the ordered result needs just one int32 per document.
    """
    rows = base.public_rows if public else np.arange(base.n, dtype=np.int32)
    dropped = masked[base.public_mask[masked]] if public and len(masked) else masked
    if len(dropped):
        slots = np.searchsorted(rows, dropped) if public else dropped
        if delta is not None:
            updated = (
                delta.public_rows if public else np.arange(delta.n, dtype=np.int32)
            )
            # An update with unchanged visibility keeps the same sorted slots.
            if len(updated) == len(dropped) and all(
                base.ids[i] == delta.ids[j]
                for i, j in zip(dropped, updated, strict=True)
            ):
                rows = rows.copy()
                rows[slots] = ~updated
                rows.flags.writeable = False
                return rows
        rows = np.delete(rows, int(slots[0]) if len(slots) == 1 else slots)
    if delta is not None:
        added = delta.public_rows if public else np.arange(delta.n, dtype=np.int32)
        if len(added):
            offsets = np.fromiter(
                (bisect_left(base.ids, delta.ids[r]) for r in added),
                np.int32,
                len(added),
            )
            slots = np.searchsorted(rows, offsets)
            rows = np.insert(rows, slots, ~added)
    rows.flags.writeable = False
    return rows


@dataclass(frozen=True, slots=True)
class Catalog:
    generation: int
    base: CatalogSegment
    base_alive: np.ndarray
    delta: CatalogSegment | None
    masked: np.ndarray
    indexes: dict
    spaces: dict
    public_rows: np.ndarray
    public_digest: str
    space_has_public: frozenset[str]
    graph_state: graph.GraphState
    document_generation: int

    @property
    def graphs(self):
        return self.graph_state.indexes

    @classmethod
    def create(
        cls,
        app,
        generation,
        base,
        alive,
        masked,
        delta,
        graph_state,
        *,
        document_generation=None,
    ):
        graphs = graph_state.indexes
        alive.flags.writeable = masked.flags.writeable = False
        spaces, indexes = base.spaces, base.indexes
        public_spaces = base.space_has_public
        if delta or len(masked):
            spaces = {**spaces, **(delta.spaces if delta else {})}
            dropped = masked[base.public_mask[masked]]
            remaining = set(delta.space_has_public) if delta else set()
            for space in base.space_has_public:
                count = base.public_counts[space]
                mapping = base.indexes[space].doc_to_pos
                if count > len(dropped) or (
                    mapping is not None
                    and count > np.count_nonzero(mapping[dropped] >= 0)
                ):
                    remaining.add(space)
            public_spaces = frozenset(remaining)
            # A fully masked space would change dense-first routing relative to
            # a cold load. Only small spaces can have lost every member.
            for space, index in base.indexes.items():
                if (
                    index.doc_count <= len(masked)
                    and (delta is None or space not in delta.indexes)
                    and (index.doc_rows is None or not alive[index.doc_rows].any())
                ):
                    del spaces[space]
            order = partial(_merged_rows, base, masked, delta)
            indexes = {
                space: retrieval.CompositeSpaceIndex(
                    base.indexes.get(space),
                    alive,
                    delta.indexes.get(space) if delta else None,
                    order,
                )
                for space in spaces
            }
        if graphs:
            indexes = {**indexes, **graphs}
            spaces = {**spaces, **dict.fromkeys(graphs, ("graph", 0))}
            public_spaces = public_spaces.union(
                s for s, index in graphs.items() if index.public_count
            )
        return cls(
            generation,
            base,
            alive,
            delta,
            masked,
            indexes,
            spaces,
            _merged_rows(base, masked, delta, public=True),
            digest(["__public__", app, generation]),
            public_spaces,
            graph_state,
            generation if document_generation is None else document_generation,
        )

    @property
    def vector_dtype(self):
        return self.base.vector_dtype

    @property
    def segment(self):
        # Let the common, compacted case use the physical segment directly.
        return self if self.delta or len(self.masked) or self.graphs else self.base

    @property
    def public(self):
        return PublicSetView(self)

    @property
    def public_docs(self):
        return CatalogDocSequence(self.segment, self.public_rows)

    @property
    def docs(self):
        return CatalogDocsMapping(self)

    def resolve(self, code):
        if code < 0:
            assert self.delta is not None
            return self.delta, ~code
        return self.base, code

    def lookup(self, doc_id):
        if self.delta is not None:
            row = self.delta.id_to_row.get(doc_id)
            if row is not None:
                return self.delta, row
        row = self.base.id_to_row.get(doc_id)
        if row is not None and self.base_alive[row]:
            return self.base, row
        return None

    def _code(self, doc_id):
        pair = self.lookup(doc_id)
        if pair is None:
            raise KeyError(doc_id)
        seg, row = pair
        return row if seg is self.base else ~row

    def select(self, allowed, hidden, tags=None):
        """Keep filtered requests in document ID order with only a row array."""
        if isinstance(allowed, PublicSetView) and tags:
            public = self.public_docs
            matched = None
            for name, values in sorted(tags.items()):
                labels = [values] if isinstance(values, str) else values
                postings = [public.tag_positions(name, v) for v in labels]
                union = np.unique(np.concatenate(postings))
                matched = (
                    union
                    if matched is None
                    else np.intersect1d(matched, union, assume_unique=True)
                )
                if not len(matched):
                    break
            assert matched is not None
            if hidden:
                matched = np.setdiff1d(
                    matched, public.positions(hidden), assume_unique=True
                )
            rows = self.public_rows[matched]
        elif isinstance(allowed, PublicSetView):
            if not hidden:
                return self.public_docs
            excluded = self.public_docs.positions(hidden)
            if not len(excluded):
                return self.public_docs
            rows = np.delete(
                self.public_rows, int(excluded[0]) if len(excluded) == 1 else excluded
            )
        else:
            rows = np.fromiter(
                (self._code(key) for key in sorted(allowed - hidden)), np.int32
            )
        rows.flags.writeable = False
        return CatalogDocSequence(self.segment, rows)


def _column(values, dtype):
    column = np.asarray(values, dtype=dtype)
    column.flags.writeable = False
    return column


def _attribute(values, dtype):
    """Share a scalar for uniform metadata while preserving read-only indexing."""
    column = _column(values, dtype)
    if len(column) and np.all(column == column[0]):
        return np.broadcast_to(column[0], column.shape)
    return column


def _load_segment(
    db, app, vector_dtype, changed=None, *, ivf_min_docs=retrieval.DEFAULT_IVF_MIN_DOCS
):
    # Pass one reads layout and metadata only. Compact growable columns avoid
    # retaining a Python int/float per value while the row count is unknown.
    ids = []
    revisions, published = array("q"), array("d")
    lengths, public, codes = array("i"), array("b"), array("i")
    metadata = []
    common_metadata = {}
    vocab = {}
    tags = defaultdict(lambda: array("i"))
    graph_rows = defaultdict(lambda: array("i"))
    sizes: dict[str, retrieval.SpaceSize] = {}
    # A single update fits in one row. Stream larger batches in two passes
    # so even 4,096 very large BLOBs never coexist in Python memory.
    keys = sorted(changed) if changed is not None else None
    rows = _segment_rows(db, app, keys)
    if keys is not None and len(keys) == 1:
        rows = list(rows)
        payloads = ((r["vectors"], r["vector_layout"]) for r in rows)
    else:
        payloads = _segment_rows(db, app, keys, vectors_only=True)
    for row, r in enumerate(rows):
        # The ID tuple and row lookup already share this string. Interning
        # every unique document also allocates a process-wide hash table.
        ids.append(r["id"])
        revisions.append(r["revision"])
        published.append(np.nan if r["published"] is None else r["published"])
        lengths.append(r["length"])
        body = json.loads(r["body"])
        for space in body.get("graph_spaces", ()):
            graph_rows[space].append(row)
        public.append(body.get("visibility") == "public")
        meta = body.get("metadata")
        blob = packed(meta).encode() if meta else None
        if blob and len(blob) <= 1024:
            # Repeated host tags are common. Bound temporary lookup storage
            # when each document carries different metadata.
            if len(common_metadata) < 4096:
                common_metadata.setdefault(blob, blob)
            blob = common_metadata.get(blob, blob)
        metadata.append(blob)
        code = -1
        if meta:
            cluster = meta.get("cluster")
            if isinstance(cluster, str) and cluster:
                code = vocab.setdefault(sys.intern("tag:" + cluster), len(vocab))
            for key, value in meta.items():
                values = value if isinstance(value, list) else [value]
                for tag in {v for v in values if isinstance(v, str)}:
                    tags[sys.intern(key), sys.intern(tag)].append(row)
        codes.append(code)
        layout = (
            json.loads(r["vector_layout"])
            if r["vector_layout"]
            else vectors.legacy_layout_from_len(r["blob_len"])
        )
        for space, kind, width, parts in layout:
            if space not in sizes:
                sizes[space] = retrieval.SpaceSize(kind, width)
            sizes[space].count(parts)

    doc_ids = tuple(ids)
    del ids, common_metadata
    n = len(doc_ids)
    public_mask = _attribute(public, bool)
    builders = {
        name: retrieval.IndexBuilder(size.allocate(n, vector_dtype, doc_ids))
        for name, size in sorted(sizes.items())
    }
    # Pass two immediately copies each borrowed BLOB slice into its final array.
    for row, (blob, layout) in enumerate(payloads):
        for space, _, parts in vectors.buffer_rows(blob, layout):
            builders[space].append(row, parts)
            del parts
        del blob
    return CatalogSegment(
        n=n,
        ids=doc_ids,
        id_to_row={doc: i for i, doc in enumerate(doc_ids)},
        revisions=_attribute(revisions, np.int64),
        published=_column(published, np.float64),
        lengths=_attribute(lengths, np.int32),
        public_mask=public_mask,
        public_rows=_column(np.flatnonzero(public_mask), np.int32),
        metadata_blobs=tuple(metadata),
        cluster_vocab=tuple(vocab),
        cluster_codes=_column(codes, np.int32),
        tag_postings={key: _column(rows, np.int32) for key, rows in tags.items()},
        graph_rows={key: _column(rows, np.int32) for key, rows in graph_rows.items()},
        spaces={name: (size.kind, size.width) for name, size in sizes.items()},
        # Only full loads and compactions train a partition. Live updates
        # remain directly searchable in a small, unpartitioned delta.
        indexes={
            name: builder.finish(ivf_min_docs=ivf_min_docs if changed is None else None)
            for name, builder in builders.items()
        },
        vector_dtype=vector_dtype,
    )


def _segment_rows(db, app, keys, *, vectors_only=False):
    if vectors_only:
        query = "SELECT vectors,vector_layout FROM documents d"
    else:
        payload = ",d.vectors" if keys is not None and len(keys) == 1 else ""
        query = f"""SELECT d.id,d.revision,d.body,d.length,d.vector_layout,
                           length(d.vectors) AS blob_len,p.created AS published{payload}
                    FROM documents d LEFT JOIN published p USING(app,id)"""
    query += " WHERE d.app=? AND d.body IS NOT NULL"
    if keys is None:
        yield from db.execute(query + " ORDER BY d.id", (app,))
        return
    # The caller sorts keys before chunking, preserving global document order.
    for start in range(0, len(keys), 500):
        batch = keys[start : start + 500]
        params = ",".join("?" for _ in batch)
        yield from db.execute(
            query + f" AND d.id IN ({params}) ORDER BY d.id", (app, *batch)
        )


def _carry_delta(old, fresh, changed):
    """Combine sorted changed rows with the unchanged part of the previous delta.

    A run is a contiguous slice in the destination. Gaps in source positions
    (tombstones, replacements, or missing spaces) are handled by IndexBuilder.
    """
    if old is None:
        return fresh if fresh.n else None
    keep = np.fromiter(
        (i for i, key in enumerate(old.ids) if key not in changed), np.int32
    )
    if not len(keep):
        return fresh if fresh.n else None
    if not fresh.n and len(keep) == old.n:
        return old

    ids = tuple(merge((old.ids[i] for i in keep), fresh.ids))
    n = len(ids)
    id_to_row = {key: i for i, key in enumerate(ids)}
    runs = []
    sizes = {}
    metadata = [None] * n
    revisions = np.empty(n, np.int64)
    lengths = np.empty(n, np.int32)
    published = np.empty(n, np.float64)
    public = np.empty(n, bool)
    codes = np.full(n, -1, np.int32)
    vocab = {}
    tags = {}
    graph_rows = {}
    for src, selected in ((old, keep), (fresh, np.arange(fresh.n, dtype=np.int32))):
        if not len(selected):
            continue
        target = np.fromiter(
            (id_to_row[src.ids[i]] for i in selected), np.int32, len(selected)
        )
        remap = np.full(src.n, -1, np.int32)
        remap[selected] = target
        revisions[target] = src.revisions[selected]
        lengths[target] = src.lengths[selected]
        published[target] = src.published[selected]
        public[target] = src.public_mask[selected]
        for i, j in zip(selected, target, strict=True):
            metadata[j] = src.metadata_blobs[i]
        if src.cluster_vocab:
            selected_codes = src.cluster_codes[selected]
            translate = np.full(len(src.cluster_vocab) + 1, -1, np.int32)
            for code in np.unique(selected_codes):
                if code >= 0:
                    translate[code] = vocab.setdefault(
                        src.cluster_vocab[code], len(vocab)
                    )
            codes[target] = translate[selected_codes]
        for source, output in ((src.tag_postings, tags), (src.graph_rows, graph_rows)):
            for key, postings in source.items():
                moved = remap[postings]
                moved = moved[moved >= 0]
                if len(moved):
                    if key in output:
                        moved = np.sort(np.concatenate((output[key], moved)))
                    output[key] = _column(moved, np.int32)

        for space, index in src.indexes.items():
            pos, dest = selected, target
            if index.doc_to_pos is not None:
                pos = index.doc_to_pos[selected]
                present = pos >= 0
                pos, dest = pos[present], target[present]
                if not len(pos):
                    continue
            size = sizes.setdefault(space, retrieval.SpaceSize(*src.spaces[space]))
            size.count_from(index, pos)
            # Break only where rows from the other segment could interleave.
            start = 0
            for stop in [*(np.flatnonzero(np.diff(dest) > 1) + 1), len(dest)]:
                runs.append(
                    (int(dest[start]), space, index, pos[start:stop], dest[start:stop])
                )
                start = stop

    builders = {
        space: retrieval.IndexBuilder(size.allocate(n, old.vector_dtype, ids))
        for space, size in sorted(sizes.items())
    }
    for _, space, index, pos, dest in sorted(runs, key=lambda run: run[0]):
        builders[space].copy_from(index, pos, dest)
    return CatalogSegment(
        n=n,
        ids=ids,
        id_to_row=id_to_row,
        revisions=_column(revisions, np.int64),
        published=_column(published, np.float64),
        lengths=_column(lengths, np.int32),
        public_mask=_column(public, bool),
        public_rows=_column(np.flatnonzero(public), np.int32),
        metadata_blobs=tuple(metadata),
        cluster_vocab=tuple(vocab),
        cluster_codes=_column(codes, np.int32),
        tag_postings=tags,
        graph_rows=graph_rows,
        spaces={name: (size.kind, size.width) for name, size in sizes.items()},
        indexes={name: builder.finish() for name, builder in builders.items()},
        vector_dtype=old.vector_dtype,
    )


def _hybrid_ivf_changed(base, masked, delta, ivf_min_docs):
    """A new training sample can change every IVF list after compaction."""
    additions = delta.indexes if delta else {}
    for space in base.indexes.keys() | additions.keys():
        old, new = base.indexes.get(space), additions.get(space)
        if not isinstance(old or new, retrieval.DenseIndex):
            continue
        removed = masked
        if old is None:
            removed = masked[:0]
        elif old.doc_to_pos is not None:
            removed = old.doc_to_pos[masked]
            removed = removed[removed >= 0]
        if not len(removed) and new is None:
            continue
        if old is not None and old.ivf is not None:
            return True
        # A previously unpartitioned space may cross the threshold or lose
        # its last multi-part row. Avoid compacting mixed-part spaces.
        if new is not None and new.starts is not None:
            continue
        count = new.doc_count if new else 0
        if old is not None:
            count += old.doc_count - len(removed)
            if old.starts is not None:
                extra = (old.ends[removed] - old.starts[removed] - 1).sum()
                if len(old.matrix) - old.doc_count > extra:
                    continue
        if count >= ivf_min_docs:
            return True
    return False


def _advance(db, app, cached, generation, ivf_min_docs):
    """Return None if the change log cannot prove continuity or we need compaction."""
    gap = generation - cached.generation
    if not 0 < gap <= MAX_CHANGELOG:
        return None
    rows = db.execute(
        """SELECT generation,id FROM catalog_changes
           WHERE app=? AND generation>? AND generation<=? ORDER BY generation""",
        (app, cached.generation, generation),
    ).fetchall()
    if (
        len(rows) != gap
        or rows[0][0] != cached.generation + 1
        or rows[-1][0] != generation
    ):
        return None
    changed = {row[1] for row in rows}
    edges = EDGES_CHANGED in changed
    if (
        edges
        and not db.execute(
            "SELECT 1 FROM documents WHERE app=? AND id=?", (app, EDGES_CHANGED)
        ).fetchone()
    ):
        changed.remove(EDGES_CHANGED)
    base = cached.base
    touched = changed.union(cached.delta.ids if cached.delta else ())
    # Previously deleted base rows also count, bounding a delete-only workload.
    touched.update(base.ids[i] for i in cached.masked)
    if len(touched) > max(DELTA_FLOOR, int(DELTA_RATIO * base.n)):
        return None
    if changed:
        masked = np.fromiter(
            (base.id_to_row[k] for k in touched if k in base.id_to_row), np.int32
        )
        masked.sort()
        alive = cached.base_alive.copy()
        alive[masked] = False
        fresh = _load_segment(db, app, base.vector_dtype, changed)
        delta = _carry_delta(cached.delta, fresh, changed)
    else:
        masked, alive, delta = cached.masked, cached.base_alive, cached.delta
    state = cached.graph_state
    if (
        edges
        or state.indexes
        or db.execute(
            "SELECT 1 FROM embedding_spaces WHERE app=? AND kind='graph' LIMIT 1",
            (app,),
        ).fetchone()
    ):
        state = graph.advance(db, app, cached, generation, changed, masked, delta)
        if state is None:
            return None
        # Keep graph-only edits incremental. When the dense population itself
        # changes, querying stale centroids plus unconditional delta proposals
        # could give a different hybrid slate than a newly opened reader.
        if (
            state.indexes
            and (len(masked) or delta is not None)
            and _hybrid_ivf_changed(base, masked, delta, ivf_min_docs)
        ):
            return None
    return Catalog.create(
        app, generation, base, alive, masked, delta, state,
        document_generation=generation if changed else cached.document_generation,
    )


def _watermarks(db, scope, actor, now, request_id, popular_since, inventory):
    """Compare the same indexed reads before and after the transaction-free draw.

    Reusing one statement limits thread handoffs under the writer lock.
    The snapshot already ruled out a matching request ID. A concurrent
    winner changes the first column.
    """
    app, surface, revision = scope
    # A prune can remove a previously unreferenced inventory during scoring.
    # Ignore newly staged rows: concurrent creators insert the same payload.
    base, delta = inventory.required_keys()
    return db.execute(
        """SELECT
          EXISTS(SELECT 1 FROM decisions WHERE app=:app AND request_id=:request) AS decided,
          (SELECT generation FROM catalogs WHERE app=:app) AS generation,
          (SELECT generation FROM erasures WHERE app=:app) AS erasures,
          (SELECT MAX(revision) FROM policies WHERE app=:app AND surface=:surface) AS policy,
          (SELECT revision FROM profiles WHERE app=:app AND actor=:actor) AS profile,
          (SELECT COUNT(*) FROM events WHERE app=:app AND actor=:actor AND effective=1
             AND received<=:now AND occurred<=:now) AS events,
          NOT EXISTS(SELECT 1 FROM decisions
             WHERE app=:app AND actor=:actor AND surface=:surface) AS first_feed,
          CASE WHEN :tail_app IS NOT NULL AND :tail_app != :app THEN
             (SELECT generation FROM erasures WHERE app=:tail_app) END AS tail_erasures,
          CASE WHEN :since IS NOT NULL THEN EXISTS(
             SELECT 1 FROM events NOT INDEXED WHERE rowid>:since
             AND app=:app AND surface=:surface AND effective=1
             AND received<=:now AND occurred<=:now
             AND json_extract(body,'$.action')='$visible') END AS popular_changed,
          (SELECT COUNT(*) FROM feed_inventories
             WHERE id IN (:base, :delta) AND app=:app) AS inventories,
          (SELECT version FROM vw_active
             WHERE app=:app AND surface=:surface AND policy_revision=:rev) AS vw,
          COALESCE((SELECT version FROM scorer_activations
             WHERE app=:app AND surface=:surface AND policy_revision=:rev
             ORDER BY seq DESC LIMIT 1), 0) AS logistic,
          (SELECT frozen FROM adaptive_state
             WHERE app=:app AND surface=:surface AND policy_revision=:rev) AS frozen,
          t.version, t.parent, t.logistic AS trial_logistic, t.started, t.ends, t.horizon,
          a.enrolled, a.treatment
        FROM (SELECT 1)
        LEFT JOIN adaptive_trials t ON t.app=:app AND t.surface=:surface
             AND t.policy_revision=:rev AND t.status='running'
        LEFT JOIN adaptive_actors a ON a.app=t.app AND a.surface=t.surface
             AND a.policy_revision=t.policy_revision AND a.version=t.version AND a.actor=:actor""",
        {
            "app": app,
            "surface": surface,
            "rev": revision,
            "actor": actor,
            "now": now,
            "request": request_id,
            "since": popular_since[0] if popular_since else None,
            "tail_app": popular_since[1] if popular_since else None,
            "base": base,
            "delta": delta,
        },
    ).fetchone()


@dataclass(slots=True)
class _Recommendation:
    started: float
    scope: tuple[str, str, int]
    actor: str
    now: float
    body: dict
    fingerprint: str
    profile_revision: int
    policy: dict
    snapshot: Catalog
    docs: CatalogDocSequence
    inventory: feed.InventoryPlan
    prepare: Callable
    interests: dict
    all_refs: dict
    query_counts: dict
    info: dict
    popular_since: Row | None
    watermarks: Row
    active: Row | dict | None
    operations: list
    recover: bool


@dataclass(slots=True)
class _Decision:
    response: dict
    impressions: list[tuple]
    row: tuple


class Engine:
    def __init__(
        self,
        *,
        vector_dtype: VectorDType = "float16",
        ivf_min_docs: int = retrieval.DEFAULT_IVF_MIN_DOCS,
    ):
        if vector_dtype not in ("float16", "float32"):
            raise ValueError("vector_dtype must be 'float16' or 'float32'")
        if type(ivf_min_docs) is not int or ivf_min_docs < 1:
            raise ValueError("ivf_min_docs must be a positive integer")
        self.vector_dtype = vector_dtype
        self.ivf_min_docs = ivf_min_docs
        self.cache = {}
        self._pending = WeakKeyDictionary()
        self._filtered_digests = {}
        self.base_groups = {}
        self.groups = {}
        self.lock = RLock()

    def delete_profile(self, db, app: str, actor: Mapping[str, str]) -> dict[str, bool]:
        return delete_profile(db, app, actor)

    def edges(self, db, app: str, body: Mapping, now: float | None = None) -> dict:
        """Validate the entire batch before writing, even for embedded callers."""
        try:
            space, edges = vectors.edge_batch(body)
        except vectors.InvalidEdge as exc:
            raise Failure(400, "invalid_edge", str(exc)) from None
        except vectors.IncompatibleSpace as exc:
            raise Failure(400, "incompatible_space", str(exc)) from None
        registered = db.execute(
            "SELECT kind,width FROM embedding_spaces WHERE app=? AND space=?",
            (app, space),
        ).fetchone()
        if space == vectors.LEGACY or registered and tuple(registered) != ("graph", 0):
            raise Failure(
                400,
                "incompatible_space",
                "Unknown space or incompatible representation or dimension.",
            )
        ts = time.time() if now is None else float(now)
        applied = []
        for source, relation, target, revision, deleted, w, rw in edges:
            key = (app, space, source, relation, target)
            fp = digest([deleted, w, rw])
            previous = db.execute(
                """SELECT revision,fingerprint FROM graph_edges
                   WHERE app=? AND space=? AND source_id=? AND relation=? AND target_id=?""",
                key,
            ).fetchone()
            if not same_revision(previous, revision, fp):
                deleted_at = ts if deleted else None
                applied.append(
                    (*key, revision, fp, w, rw, int(not deleted), "edge", deleted_at)
                )
        if applied:
            if registered is None:
                db.execute(
                    "INSERT INTO embedding_spaces VALUES (?,?,'graph',0)", (app, space)
                )
            db.executemany(_WRITE_EDGES, applied)
            _catalog_change(db, app, EDGES_CHANGED, (row[1:5] for row in applied), ts)
        return {
            "space_id": space,
            "applied": len(applied),
            "unchanged": len(edges) - len(applied),
        }

    def document(self, db, app, doc, revision, body, now=None):
        old = db.execute(
            "SELECT revision,fingerprint,body FROM documents WHERE app=? AND id=?",
            (app, doc),
        ).fetchone()
        fingerprint = digest(body)
        if same_revision(old, revision, fingerprint):
            return {"revision": revision}
        ts = time.time() if now is None else float(now)
        blob, layout, attributes = None, None, None
        graphs = {}
        if body:
            # The host owns the original parts. The fingerprint still covers
            # the entire write, including the unnormalized inputs.
            attrs = {k: body[k] for k in ("visibility", "metadata") if k in body}
            parts = body["parts"]
            if any(isinstance(p, dict) and "text" in p for p in parts):
                raise Failure(
                    400,
                    "vectors_required",
                    "Encode text in the host and publish vector parts at a higher revision.",
                )
            blocks = validated(db, app, parts, register=True, source_id=doc)
            graphs = {s: b for s, b in blocks.items() if b.kind == "graph"}
            if graphs:
                # Empty graph parts still participate in fusion, even with no edges.
                attrs["graph_spaces"] = sorted(graphs)
            attributes = packed(attrs)
            blob, layout = vectors.encode(blocks)
            db.execute(
                "INSERT OR IGNORE INTO published VALUES (?,?,?)",
                (app, doc, ts),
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
        changes = ()
        if graphs or old and old["body"] and "graph_spaces" in json.loads(old["body"]):
            changes = _sync_inline(db, app, doc, revision, graphs)
        _catalog_change(db, app, doc, changes, ts)
        return {"revision": revision}

    def _pending_catalog(self, db, app):
        # The marker rolls back with its writes, even on ROLLBACK TO SAVEPOINT.
        # A generation, ID and revision can all be reused after a rollback.
        pending = self._pending.get(db)
        if not pending or app not in pending:
            return None
        token, snapshot = pending[app]
        if (
            db.execute(
                "SELECT 1 FROM sqlite_temp_master WHERE name='tiny_rec_snapshots'"
            ).fetchone()
            and db.execute(
                "SELECT 1 FROM temp.tiny_rec_snapshots WHERE app=? AND token=?",
                (app, token),
            ).fetchone()
        ):
            return snapshot
        del pending[app]
        return None

    def _stage_catalog(self, db, app, snapshot):
        # A reused connection can switch to query-only mode after prior writes.
        # In that case return the snapshot to the caller without caching it.
        if db.execute("PRAGMA query_only").fetchone()[0]:
            return
        db.execute(
            "CREATE TEMP TABLE IF NOT EXISTS tiny_rec_snapshots(app TEXT PRIMARY KEY,token BLOB)"
        )
        token = secrets.token_bytes(16)
        db.execute(
            "INSERT OR REPLACE INTO temp.tiny_rec_snapshots VALUES (?,?)",
            (app, token),
        )
        self._pending.setdefault(db, {})[app] = token, snapshot

    def catalog(self, db, app):
        with self.lock:
            # Keep one SQLite read snapshot across the generation check and
            # both passes. Don't commit or roll back an embedded caller's work.
            own_snapshot = not db.in_transaction
            # A fresh HTTP read connection has no pending edits.
            private = not own_snapshot and db.total_changes > 0
            if own_snapshot:
                db.execute("BEGIN")
            try:
                row = db.execute(
                    "SELECT generation FROM catalogs WHERE app=?", (app,)
                ).fetchone()
                generation = row[0] if row else 0
                cached = self.cache.get(app)
                if cached and cached.generation == generation:
                    if self._pending and isinstance(db, Connection):
                        self._pending.get(db, {}).pop(app, None)
                    return cached
                if isinstance(db, Connection):
                    pending = self._pending_catalog(db, app)
                    if pending is not None:
                        if pending.generation == generation and private:
                            return pending
                        del self._pending[db][app]
                        cached = pending
                        del pending
                snapshot = cached
                if cached is not None and cached.generation != generation:
                    snapshot = _advance(db, app, cached, generation, self.ivf_min_docs)
                if snapshot is None:
                    del cached
                    if not private:
                        self.cache.pop(app, None)
                    base = _load_segment(
                        db, app, self.vector_dtype, ivf_min_docs=self.ivf_min_docs
                    )
                    snapshot = Catalog.create(
                        app,
                        generation,
                        base,
                        np.ones(base.n, bool),
                        np.empty(0, np.int32),
                        None,
                        graph.load(db, app, base),
                    )
                if not private:
                    self.cache[app] = snapshot
                elif isinstance(db, Connection):
                    self._stage_catalog(db, app, snapshot)
                return snapshot
            finally:
                if own_snapshot:
                    db.rollback()

    def _filtered_digest(self, snapshot, docs, hidden, tags=None):
        # Retain only hashes. A warm public request with hides can reuse the
        # exact digest of the sorted eligible IDs without scanning the catalog.
        key = digest([snapshot.public_digest, sorted(hidden), tags])
        cached = self._filtered_digests.get(key)
        if cached is not None:
            return cached
        if snapshot.delta is None:
            ids = [snapshot.base.ids[r] for r in docs._rows]
        else:
            ids = [seg.ids[row] for seg, row in map(snapshot.resolve, docs._rows)]
        value = digest(ids)
        with self.lock:
            if len(self._filtered_digests) >= 4:
                self._filtered_digests.pop(next(iter(self._filtered_digests)))
            self._filtered_digests[key] = value
        return value

    def _inventory_plan(
        self, db, app, snapshot, docs, options, public_scope, hidden, tags=None
    ):
        # A rolled-back generation can be reused. Keep provisional labels
        # and digests out of both process caches.
        committed = self.cache.get(app) is snapshot
        subsets = self.groups if committed else {}
        if public_scope and not tags:
            public = snapshot.public
            dropped = sorted(i for i in hidden if i in public)
            if 10 * len(dropped) <= len(public):
                generation, public_digest = snapshot.generation, snapshot.public_digest
                # Edges cannot change a fully host-labeled inventory. Reuse
                # its historical IDs, revisions, labels and publication dates
                # across standalone edge refreshes of this document snapshot.
                if (
                    options.cluster_field == "cluster"
                    and snapshot.public_rows is snapshot.base.public_rows
                    and snapshot.base.public_tagged
                    and snapshot.document_generation != generation
                ):
                    generation = snapshot.document_generation
                    public_digest = digest(["__public__", app, generation])
                return feed.InventoryPlan(
                    db,
                    app,
                    docs,
                    generation,
                    options,
                    self.base_groups if committed else {},
                    public_digest,
                    subsets=subsets,
                    public_docs=snapshot.public_docs,
                    dropped=dropped,
                )
        ids_digest = (
            self._filtered_digest(snapshot, docs, hidden, tags)
            if public_scope and committed
            else None
        )
        return feed.InventoryPlan(
            db, app, docs, snapshot.generation, options, subsets, ids_digest
        )

    def _inventory(self, db, app, snapshot, docs, options, public_scope, hidden):
        plan = self._inventory_plan(
            db, app, snapshot, docs, options, public_scope, hidden
        )
        result = plan.resolve()
        plan.persist(db)
        plan.publish()
        return result

    def _read_recommend_state(self, db, app, body, now):
        """Return an idempotent response or all inputs for a database-free draw."""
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
            else {key for key in scope["document_ids"] if key in catalog}
        )
        if prev:
            old = json.loads(prev["response"])
            valid = now < prev["created"] + DECISION_TTL and all(
                i["document_id"] in allowed
                and i["document_id"] not in hidden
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
        tags = scope.get("tags")
        docs = snapshot.select(allowed, hidden, tags)
        options = feed.Settings(**policy.get("feed", {}))
        exp = feed.experiment(policy, app, actor, surface)
        control = exp["control"] if exp and exp["arm"] == "control" else None
        # A public topic card may seed a feed even when the host only wants to
        # display articles. Restricted source vectors require current authorization.
        # Hidden items stay out of eligible displays while keeping signed affinity.
        source_ids = public if allowed is public else public.with_sources(allowed)
        interests = defaultdict(list)

        def add(blocks, weight, centers=None):
            for space, block in blocks.items():
                if (
                    not block.rows
                    or options.space_weights
                    and space not in options.space_weights
                ):
                    continue
                rows = (
                    [centers[space]]
                    if centers is not None and block.kind == "dense"
                    else block.rows
                )
                interests[space].extend((row, weight) for row in rows)

        pos_sources = {k: w for k, w in weights.items() if w > 0 and k in source_ids}
        if len(pos_sources) > 6:
            compress_weights = options.space_weights
            if not compress_weights and routing.dense_default(
                db, app, surface, policy.get("feed", {})
            ):
                compress_weights = {
                    s: 1.0
                    for s, (kind, _) in snapshot.spaces.items()
                    if kind == "dense"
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
        requested = set(body.get("seed_document_ids", []))
        seed_ids = requested & source_ids
        for k in sorted(seed_ids):
            add(catalog[k]["blocks"], 1.0, catalog[k]["center"])
        # Published restricted IDs still require explicit authorization. Only
        # vertices without a document can enter through the latent seed path.
        latent_seeds = set()
        for space, index in snapshot.graphs.items():
            if options.space_weights and space not in options.space_weights:
                continue
            for k in sorted(requested - seed_ids):
                if k not in catalog and index.vertex(k) is not None:
                    interests[space].append((("vertex", k), 1.0))
                    latent_seeds.add(k)
        temporary = validated(db, app, body.get("seed_vectors", []))
        query_counts = {space: len(b.rows) for space, b in temporary.items()}
        for block in temporary.values():
            if block.kind == "graph":
                # Explicit request anchors follow the same authorization rules
                # as named seeds. Filtering display tags never limits sources.
                rows = [
                    {
                        k: w
                        for k, w in row.items()
                        if k in source_ids or k not in catalog
                    }
                    for row in block.rows
                ]
                block.rows = [row for row in rows if row]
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
        inventory = self._inventory_plan(
            db, app, snapshot, docs, options, allowed is public, hidden, tags
        )
        queries = [
            {space: vectors.center(vectors.Block(block.kind, [row]))}
            for space, block in temporary.items()
            if space in interests
            for row in block.rows
        ]
        # Check only new events under lock. SQLite takes app from the MAX
        # row. Even a different app can free that rowid for reuse, so also
        # check its erasure generation when validating the draw.
        popular_since = None
        if control == "popular":
            popular_since = db.execute(
                "SELECT COALESCE(MAX(rowid), 0), app FROM events"
            ).fetchone()
        marks = _watermarks(
            db,
            scope_key,
            actor,
            now,
            body["request_id"],
            popular_since,
            inventory,
        )
        prepare = partial(
            feed.prepare,
            feed.history(db, app, actor, now),
            bool(marks["first_feed"]),
            now,
            catalog,
            docs,
            sources=source_ids,
            weights=effective_weights,
            seeds=seed_ids | latent_seeds,
            options=options,
            control=control,
            queries=queries,
        )
        info = {
            "strategy": strategy,
            "catalog_generation": generation,
            "requested": body["limit"],
            "history_complete": body.get("history_complete", False),
            "experiment": exp,
            "eligibility_mode": scope["mode"],
        }
        if control == "popular":
            counts = dict(
                db.execute(
                    """SELECT document_id,COUNT(DISTINCT token) FROM events
                WHERE app=? AND surface=? AND effective=1 AND occurred<=? AND received<=?
                AND json_extract(body,'$.action')='$visible' GROUP BY document_id""",
                    (app, surface, now, now),
                )
            )
            docs = CatalogDocSequence(snapshot.segment, docs._rows, counts)
        operations = []
        recover = False
        try:
            active, operations = rollout.plan_choice(
                db, scope_key, actor, now, strategy, info, pending_ops=operations
            )
        except SQLiteError:
            raise
        except Exception:
            if marks["frozen"] is None:
                raise
            active = None
            recover = True
        return _Recommendation(
            started=started,
            scope=scope_key,
            actor=actor,
            now=now,
            body=body,
            fingerprint=fp,
            profile_revision=rev,
            policy=policy,
            snapshot=snapshot,
            docs=docs,
            inventory=inventory,
            prepare=prepare,
            interests=interests,
            all_refs=all_refs,
            query_counts=query_counts,
            info=info,
            popular_since=popular_since,
            watermarks=marks,
            active=active,
            operations=operations,
            recover=recover,
        )

    def _compute_recommend(self, state):
        """Cluster, rank and serialize without holding an HTTP transaction."""
        app, surface, revision = state.scope
        body, actor, policy = state.body, state.actor, state.policy
        snapshot, docs = state.snapshot, state.docs
        interests, all_refs = state.interests, state.all_refs
        key, groups = state.inventory.resolve()
        info, selection, past = state.prepare(groups)
        info.update(state.info, inventory=key)
        state.info = info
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

        active = state.active
        try:
            selected, audit = draw(active)
        except Exception:
            if not active and (state.watermarks["frozen"] is None or state.recover):
                raise
            # Retry with the identical seed, deferring any rollout changes.
            selected, audit = draw(None)
            active = None
            state.recover = True
        if state.recover:
            info["model_fallback"] = "scoring_error"
        elif (
            info["strategy"] == "dense"
            and policy.get("objective")
            and state.watermarks["frozen"] == 0
            and not any(op == "freeze" for op, _ in state.operations)
        ):
            routing.shadow(audit, snapshot.docs, all_refs, snapshot.indexes, seed)
        ranked = time.perf_counter()
        audit["feed"] = info
        audit["logistic_version"] = state.watermarks["logistic"]
        audit["embedding_spaces"] = {
            space: {"type": kind, "width": width}
            for space, (kind, width) in snapshot.spaces.items()
            if space in audit["retrieval"].get("scored", {})
        }
        audit["query_counts"] = state.query_counts
        items, impressions = [], []
        context = packed(body.get("context", {}))
        for item in selected:
            token = secrets.token_urlsafe(24)
            doc = item["document_id"]
            items.append(dict(item, impression_token=token))
            impressions.append(
                (
                    token,
                    app,
                    body["request_id"],
                    actor,
                    surface,
                    revision,
                    doc,
                    context,
                    snapshot.docs[doc]["length"],
                )
            )
        response = {
            "decision_id": secrets.token_urlsafe(18),
            "policy_revision": revision,
            "profile_revision": state.profile_revision,
            "items": items,
        }
        audit["timing_ms"] = {
            "prepare": 1000 * (prepared - state.started),
            "rank": 1000 * (ranked - prepared),
            "before_decision_write": 1000 * (time.perf_counter() - state.started),
        }
        return _Decision(
            response,
            impressions,
            (
                app,
                body["request_id"],
                actor,
                surface,
                revision,
                state.now,
                state.fingerprint,
                packed(response),
                packed(audit),
                active["version"] if active else 0,
            ),
        )

    def _current(self, db, state):
        current = _watermarks(
            db,
            state.scope,
            state.actor,
            state.now,
            state.body["request_id"],
            state.popular_since,
            state.inventory,
        )
        return current == state.watermarks

    def _commit_recommend(self, db, state, decision):
        if not rollout.apply_choice(db, state.scope, state.operations):
            return False
        state.inventory.persist(db)
        if state.recover:
            rollout.recover(db, state.scope, state.info)
        if decision.impressions:
            db.executemany(
                "INSERT INTO impressions VALUES (?,?,?,?,?,?,?,?,?)",
                decision.impressions,
            )
        db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)", decision.row)
        return True

    def recommend(self, db, app, body, now):
        """Draw in the embedded caller's transaction, leaving commit to the caller."""
        state = self._read_recommend_state(db, app, body, now)
        if isinstance(state, dict):
            return state
        decision = self._compute_recommend(state)
        if not self._commit_recommend(db, state, decision):
            raise Failure(
                503,
                "unavailable",
                "Trial state changed. Retry with the same request ID.",
            )
        state.inventory.publish()
        return decision.response

    def recommend_concurrent(self, connect_fn, app, body, now):
        """Score a WAL snapshot and validate it under a short write lock."""
        with closing(connect_fn()) as db:
            with db:
                db.execute("BEGIN")
                state = self._read_recommend_state(db, app, body, now)
            if isinstance(state, dict):
                return state
            decision = self._compute_recommend(state)
            with db:
                db.execute("BEGIN IMMEDIATE")
                if not self._current(db, state) or not self._commit_recommend(
                    db, state, decision
                ):
                    # The writer already owns this transaction. Re-read once
                    # against current state without pinning a stale catalog
                    # or its inventory while we rebuild the draw.
                    del state, decision
                    return self.recommend(db, app, body, now)
            state.inventory.publish()
            return decision.response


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
