"""App-scoped vector validation, compact storage and symmetric feed geometry."""

import json
import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .store import packed

# Unidentified original blobs can only match each other until explicitly claimed.
LEGACY = "__tiny_rec_legacy_384__"


class IncompatibleSpace(ValueError):
    pass


class InvalidEdge(ValueError):
    pass


@dataclass
class Block:
    kind: str
    rows: list
    # Inline documents retain relation keys for storage. Seed rows need only
    # the coalesced outgoing weights, one dict per ephemeral anchor.
    edges: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)

    @property
    def width(self):
        return 0 if self.kind in ("sparse", "graph") else self.rows[0].shape[-1]


_INLINE_FIELDS = {"relation", "target_id", "targets", "weight", "reverse_weight"}
_MUTATION_FIELDS = _INLINE_FIELDS | {"source_id", "revision", "deleted"}


def _edge_id(value):
    if not isinstance(value, str) or not value:
        raise InvalidEdge("Supply nonempty string identifiers.")
    return value


def _expand_edge(item, source_id, *, standalone=False):
    fields = _MUTATION_FIELDS if standalone else _INLINE_FIELDS
    if not isinstance(item, Mapping) or item.keys() - fields:
        raise InvalidEdge("Invalid edge fields.")
    relation = item.get("relation", "related" if standalone else None)
    if not isinstance(relation, str) or not 1 <= len(relation) <= 64:
        raise InvalidEdge("Supply a relation between 1 and 64 characters.")
    if ("target_id" in item) == ("targets" in item):
        raise InvalidEdge("Supply exactly one of target_id or targets.")
    targets = item["targets"] if "targets" in item else [item["target_id"]]
    if not isinstance(targets, list) or not targets:
        raise InvalidEdge("Supply at least one target.")
    deleted = item.get("deleted", False)
    if type(deleted) is not bool:
        raise InvalidEdge("Supply a boolean deleted flag.")
    if deleted:
        if "weight" in item or "reverse_weight" in item:
            raise InvalidEdge("Deleted edges cannot have weights.")
        weight = reverse = 0.0
    else:
        weight = item.get("weight", 1.0)
        reverse = item.get("reverse_weight", weight)
        if type(weight) not in (float, int) or not 0 < weight <= 100:
            raise InvalidEdge("Supply a positive weight at most 100.")
        if type(reverse) not in (float, int) or not 0 <= reverse <= 100:
            raise InvalidEdge("Supply a reverse weight between 0 and 100.")
        weight = float(np.float32(weight))
        reverse = float(np.float32(reverse)) or 0.0
        if weight == 0:
            raise InvalidEdge("Weight must be positive at float32 precision.")
    for target in targets:
        if _edge_id(target) == source_id:
            raise InvalidEdge("Self-loop edges are not permitted.")
        yield relation, target, weight, reverse


def edge_batch(body):
    """Expand standalone writes into unique, revisioned triples before any writes."""
    if not isinstance(body, Mapping) or body.keys() != {"space_id", "edges"}:
        raise InvalidEdge("Supply a space_id and edges.")
    space = _edge_id(body["space_id"])
    if space == LEGACY:
        raise IncompatibleSpace("Reserved space. Choose a versioned host space ID.")
    edges = body["edges"]
    if not isinstance(edges, list) or not 1 <= len(edges) <= 10000:
        raise InvalidEdge("Supply between 1 and 10000 edge mutations.")
    changes = []
    seen = set()
    for item in edges:
        if not isinstance(item, Mapping):
            raise InvalidEdge("Supply an edge mutation object.")
        source = _edge_id(item.get("source_id"))
        revision = item.get("revision")
        if type(revision) is not int or not 1 <= revision <= 2**63 - 1:
            raise InvalidEdge("Supply a positive integer revision.")
        for relation, target, w, rw in _expand_edge(item, source, standalone=True):
            key = (source, relation, target)
            if key in seen:
                raise InvalidEdge("Duplicate edge triple in batch.")
            seen.add(key)
            changes.append((*key, revision, item.get("deleted", False), w, rw))
    return space, changes


def _graph_row(part, block, source_id, is_seed):
    edges = part.get("edges")
    if not isinstance(edges, list) or len(edges) > 4096 or (is_seed and not edges):
        raise InvalidEdge("Supply up to 4096 edges and at least one for a graph seed.")
    records = {} if is_seed else block.edges
    row = {}
    for item in edges:
        for relation, target, w, rw in _expand_edge(item, source_id):
            key = (relation, target)
            if key in records:
                raise InvalidEdge("Duplicate edge triple in graph part.")
            records[key] = (w, rw)
            row[target] = row.get(target, 0.0) + w
    return row


def unit(matrix):
    # Scale before squaring so finite large or tiny inputs cannot overflow a norm.
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError
    scale = np.abs(x).max(axis=1, keepdims=True)
    if not scale.all():
        raise ValueError
    x = x / scale
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("<f4")


def parse(parts, *, is_seed=False, source_id=None):
    result: dict[str, Block] = {}
    for part in parts:
        space = part["space_id"]
        kind = part.get("type", "dense")
        if space == LEGACY:
            raise IncompatibleSpace("Reserved space. Choose a versioned host space ID.")
        block = result.setdefault(space, Block(kind, []))
        if kind != block.kind:
            raise IncompatibleSpace("A space must have one representation.")
        if kind == "graph":
            _edge_id(space)
            row = _graph_row(part, block, source_id, is_seed)
        elif kind == "sparse":
            ids, values = part["indices"], part["values"]
            if any(type(i) is not int or not 0 <= i <= 2**63 - 1 for i in ids) or len(
                set(ids)
            ) != len(ids):
                raise ValueError
            row = {i: float(v) for i, v in sorted(zip(ids, values, strict=True)) if v}
            if not row or any(
                not math.isfinite(v) or abs(v) > 3.4028234663852886e38
                for v in row.values()
            ):
                raise ValueError
            row = {i: float(np.float32(v)) for i, v in row.items()}
            if not all(row.values()):
                raise ValueError
        else:
            row = (
                unit([part["vector"]])[0] if kind == "dense" else unit(part["vectors"])
            )
            if block.rows and row.shape[-1] != block.width:
                raise IncompatibleSpace("Inconsistent row dimensions.")
        block.rows.append(row)
    return result


def check_spaces(db, app, blocks, *, register=False):
    # Validate the full set before recording any new space in the write transaction.
    missing = []
    for space, b in blocks.items():
        rec = db.execute(
            "SELECT kind,width FROM embedding_spaces WHERE app=? AND space=?",
            (app, space),
        ).fetchone()
        if rec is None and register:
            missing.append((app, space, b.kind, b.width))
        elif rec is None or tuple(rec) != (b.kind, b.width):
            raise IncompatibleSpace(
                "Unknown space or incompatible representation or dimension."
            )
    if missing:
        db.executemany("INSERT INTO embedding_spaces VALUES (?,?,?,?)", missing)


def encode(blocks):
    blob = bytearray()
    layout = []
    for space, b in blocks.items():
        if b.kind == "graph":
            continue
        lengths = []
        for row in b.rows:
            if b.kind == "sparse":
                blob.extend(np.asarray(list(row), dtype="<i8").tobytes())
                blob.extend(np.asarray(list(row.values()), dtype="<f4").tobytes())
            else:
                blob.extend(row.tobytes())
            lengths.append(len(row) if b.kind != "dense" else 1)
        layout.append((space, b.kind, b.width, lengths))
    return bytes(blob), packed(layout)


def legacy_layout(blob, space=LEGACY):
    return legacy_layout_from_len(len(blob), space)


def legacy_layout_from_len(blob_len, space=LEGACY):
    count, extra = divmod(blob_len, 384 * 4)
    if not count or extra:
        raise ValueError("Invalid legacy vector payload")
    return [(space, "dense", 384, [1] * count)]


def claim_legacy(db, app, space):
    """Explicit offline operator attestation. Never guess from dimension alone."""
    if not space or space == LEGACY:
        raise ValueError("Provide a verified host space ID")
    rows = db.execute(
        "SELECT id,vectors FROM documents WHERE app=? AND body IS NOT NULL AND vector_layout IS NULL",
        (app,),
    )
    updated = 0
    for doc, blob in rows:
        layout = legacy_layout(blob, space)
        if not updated:
            check_spaces(db, app, decode(blob, None, legacy=space), register=True)
        db.execute(
            "UPDATE documents SET vector_layout=? WHERE app=? AND id=?",
            (packed(layout), app, doc),
        )
        updated += 1
    if updated:
        db.execute(
            "INSERT INTO catalogs VALUES (?,1) ON CONFLICT(app) DO UPDATE SET generation=generation+1",
            (app,),
        )
        # A bulk layout change has no single document ID to replay.
        db.execute("DELETE FROM catalog_changes WHERE app=?", (app,))
        db.execute("DELETE FROM graph_changes WHERE app=?", (app,))
    return updated


def buffer_rows(blob, layout, *, legacy=LEGACY):
    """Yield borrowed arrays one space at a time. Callers retaining rows must copy."""
    offset = 0
    for space, kind, width, lengths in (
        json.loads(layout) if layout else legacy_layout(blob, legacy)
    ):
        if kind == "dense":
            count = len(lengths) * width
            data = np.frombuffer(blob, "<f4", count, offset)
            yield space, kind, data.reshape(len(lengths), width)
            offset += 4 * count
            continue
        rows = []
        for n in lengths:
            if kind == "sparse":
                ids = np.frombuffer(blob, "<i8", n, offset)
                vals = np.frombuffer(blob, "<f4", n, offset + 8 * n)
                offset += 12 * n
                rows.append((ids, vals))
            else:
                data = np.frombuffer(blob, "<f4", n * width, offset)
                rows.append(data.reshape(n, width))
                offset += 4 * n * width
        yield space, kind, rows
    if offset != len(blob):
        raise ValueError("Inconsistent stored vector layout")


def decode(blob, layout, *, legacy=LEGACY):
    groups = {}
    for space, kind, rows in buffer_rows(blob, layout, legacy=legacy):
        if kind == "sparse":
            rows = [dict(zip(i.tolist(), v.tolist(), strict=True)) for i, v in rows]
        groups[space] = Block(kind, list(rows))
    return groups


def center(block):
    """For grouping only. Preserve token rows for directional relevance."""
    if block.kind in ("sparse", "graph"):
        merged = defaultdict(float)
        for row in block.rows:
            for i, x in row.items():
                merged[i] += x
        if not any(merged.values()):
            merged = block.rows[0]
        length = math.sqrt(sum(x * x for x in merged.values()))
        return {i: x / length for i, x in merged.items()}
    if block.kind == "dense":
        if len(block.rows) == 1:
            return block.rows[0]
        mean = np.mean(block.rows, axis=0)
    else:
        # Sum matrices separately instead of duplicating all stored token vectors.
        mean = sum(rows.sum(axis=0) for rows in block.rows) / sum(map(len, block.rows))

    length = np.linalg.norm(mean)
    return (
        mean / length
        if length > 1e-12
        else (block.rows[0] if block.kind == "dense" else block.rows[0][0])
    )


def similarity(a, b, weights):
    """Weighted cosine over shared, enabled spaces. None means incomparable."""
    total = mass = 0.0
    for space in a:
        # A catalog view materializes centers lazily. Skip disabled spaces first.
        if weights and space not in weights or space not in b:
            continue
        v = a[space]
        other = b[space]
        weight = weights[space] if weights else 1.0
        if isinstance(v, dict):
            score = sum(x * other.get(i, 0.0) for i, x in v.items())
        else:
            score = float(v @ other)
        total += weight * score
        mass += weight
    return max(-1.0, min(1.0, total / mass)) if mass else None


def maxsim(query, document, inv_norms=None):
    result = 0.0
    for start in range(0, len(query), 128):
        q = query[start : start + 128]
        best = np.full(len(q), -np.inf, dtype=np.float32)
        for j in range(0, len(document), 512):
            slab = document[j : j + 512]
            if inv_norms is not None:
                slab = slab.astype(np.float32)
            elif slab.ctypes.data % 16:
                # Match the SIMD alignment of the same rows after compaction.
                slab = slab.copy()
            scores = q @ slab.T
            if inv_norms is not None:
                scores *= inv_norms[j : j + 512]
            best = np.maximum(best, scores.max(axis=1))
        result += float(best.sum(dtype=np.float64))
    return result
