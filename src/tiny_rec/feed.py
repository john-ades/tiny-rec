"""Decision-time semantic inventory, exposure history and selection constraints."""

import json
import math
import zlib
from collections import ChainMap, Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from threading import Lock
from typing import Literal

import numpy as np

from .store import digest, loads, packed
from .vectors import similarity

CLUSTER_VERSION = "spaces-cosine-v2"


@dataclass(frozen=True)
class Settings:
    diverse: bool = True
    strict: bool = False
    prefer_unseen: bool = True
    similarity: float = 0.9
    cluster_field: str = "cluster"
    interest_similarity: float = 0.8
    exploration: float = 0.2
    recent_seconds: int = 604800
    fresh_seconds: int = 604800
    space_weights: dict[str, float] | None = None
    retrieval_mode: str = "cascade"
    dense_first: bool | None = None
    adaptive: bool | None = None


Control = Literal[
    "no_feed", "random", "popular", "recent", "context", "greedy", "unconstrained"
]


@dataclass(frozen=True)
class Selection:
    """Request-only information. Never attach a reader's history to a catalog row."""

    groups: Mapping[str, str]
    options: Settings = Settings()
    interests: dict[str, tuple[float, dict]] = field(default_factory=dict)
    seen: dict[str, tuple[int, float]] = field(default_factory=dict)
    interacted: set[str] = field(default_factory=set)
    seeds: set[str] = field(default_factory=set)
    now: float = 0
    control: Control | None = None

    def discovery_count(self, size: int) -> int:
        return (
            math.floor(size * self.options.exploration + 0.5) if self.interests else 0
        )

    def known(self, doc: str) -> bool:
        return doc in self.seeds or doc in self.interacted or doc in self.seen


def single_space(centers, weights):
    if not centers or len(centers[0]) != 1:
        return None
    space = next(iter(centers[0]))
    if weights and space not in weights or isinstance(centers[0][space], dict):
        return None
    return space if all(len(c) == 1 and space in c for c in centers) else None


def pair_scores(docs, options):
    centers = [d["center"] for d in docs]
    space = single_space(centers, options.space_weights)
    if space:
        rows = np.stack([c[space] for c in centers])
        return lambda i: rows @ rows[i]

    # Reuse the decoded shortlist across slots. A graph paired with a dense
    # space would otherwise restore both dense rows on every comparison.
    weights = options.space_weights
    centers = [{s: c[s] for s in c if not weights or s in weights} for c in centers]

    def scores(i):
        vals = [similarity(c, centers[i], options.space_weights) for c in centers]
        return np.array([v if v is not None else -np.inf for v in vals])

    return scores


class _TaggedGroups(Mapping):
    """Borrow the catalog's host labels without decoding metadata or centers."""

    def __init__(self, docs):
        segment = docs._segment
        self._rows = docs._rows
        # A public base can share the existing ID and tag columns across
        # surfaces and generations without keeping embedding matrices alive.
        self.docs = docs
        if hasattr(segment, "base") and docs._rows is segment.base.public_rows:
            segment = segment.base
        if docs.is_public_full and not hasattr(segment, "base"):
            self.docs = None
            self.ids = segment.ids
            self.by_id = segment.id_to_row
            self.public = segment.public_mask
            self.codes = segment.cluster_codes
            self.labels = segment.cluster_vocab

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        if self.docs is None:
            return (self.ids[r] for r in self._rows)
        return (doc["id"] for doc in self.docs)

    def __getitem__(self, key):
        docs = self.docs
        if docs is None:
            row = self.by_id[key]
            if not self.public[row]:
                raise KeyError(key)
            return self.labels[self.codes[row]]
        if docs.is_public_full:
            pair = docs._segment.lookup(key)
            if pair is None:
                raise KeyError(key)
            segment, row = pair
            if not segment.public_mask[row]:
                raise KeyError(key)
        else:
            positions = docs.positions((key,))
            if not len(positions):
                raise KeyError(key)
            doc = docs[positions[0]]
            segment, row = doc._segment, doc._row
        return segment.cluster_vocab[segment.cluster_codes[row]]

    def detached(self):
        # Do not pin a catalog or its embedding matrices in the inventory cache.
        if self.docs is None:
            return self
        return {
            d["id"]: d._segment.cluster_vocab[d._segment.cluster_codes[d._row]]
            for d in self.docs
        }


def _tagged_groups(docs, options):
    segment = getattr(docs, "_segment", None)
    if segment is None or options.cluster_field != "cluster":
        return None
    rows = docs._rows
    if hasattr(segment, "base"):
        base = rows >= 0
        if np.any(segment.base.cluster_codes[rows[base]] < 0):
            return None
        if segment.delta is not None and np.any(
            segment.delta.cluster_codes[~rows[~base]] < 0
        ):
            return None
    else:
        codes = segment.cluster_codes
        if not (docs.is_public_full and len(rows) == len(codes)):
            codes = codes[rows]
        if np.any(codes < 0):
            return None
    return _TaggedGroups(docs)


def _host_group(doc, options):
    segment = getattr(doc, "_segment", None)
    if segment is not None and options.cluster_field == "cluster":
        code = segment.cluster_codes[doc._row]
        return None if code < 0 else segment.cluster_vocab[code]
    value = doc["metadata"].get(options.cluster_field)
    return "tag:" + value if isinstance(value, str) and value else None


_CLUSTER_BLOCK = 512


class _ClusterLabels(dict):
    # A filtered view can change BLAS reduction order or move a decision
    # between the weighted and single-space paths.
    borderline = False


def _center_slab(docs, positions, name):
    """Materialize one block in eligible order, including interleaved delta rows."""
    index = docs._segment.indexes[name]
    rows = docs._rows[positions]
    if not hasattr(index, "groups"):
        pos = rows if index.doc_to_pos is None else index.doc_to_pos[rows]
        return index.get_center(pos)
    centers = None
    for physical, out, pos in index.groups(rows):
        values = physical.get_center(pos)
        if centers is None:
            centers = np.empty((len(rows), values.shape[1]), np.float32)
        centers[out] = values
    return centers


def _prior_leaders(block, leaders, threshold):
    """Best earlier leader and nearest rival for each row in a query block."""
    best = np.full(len(block), -np.inf, np.float32)
    runner = best.copy()
    winner = np.zeros(len(block), np.intp)
    rows = np.arange(len(block))
    # Cap the score matrix at 16 MiB even when every document is a leader.
    for start in range(0, len(leaders), 8192):
        scores = block @ leaders[start : start + 8192].T
        ids = scores.argmax(axis=1)
        values = scores[rows, ids]
        improved = values > best
        winner[improved] = start + ids[improved]
        np.maximum(runner, np.minimum(values, best), out=runner)
        np.maximum(best, values, out=best)
        # Only a plausible winner needs a second-place check for rounding.
        if np.any(improved & (values >= threshold)):
            scores[rows, ids] = -np.inf
            np.maximum(runner, scores.max(axis=1), out=runner)
        del scores
    return winner, best, runner


def _dense_clusters(docs, missing, labels, name, threshold):
    """Block the dot products while admitting new leaders in document order."""
    keys = []
    leaders = None
    columnar = hasattr(docs, "_rows")
    margin = 0.0
    for start in range(0, len(missing), _CLUSTER_BLOCK):
        positions = missing[start : start + _CLUSTER_BLOCK]
        if columnar:
            block = _center_slab(docs, positions, name)
        else:
            block = np.asarray([docs[i]["center"][name] for i in positions], np.float32)
        if leaders is None:
            leaders = np.empty((len(missing), block.shape[1]), np.float32)
            # For unit rows allow both float32 reduction orders' forward error.
            margin = 8 * block.shape[1] * np.finfo(np.float32).eps
        # Unnormalized standalone inputs may also remain in the leader bank.
        if not columnar and np.any(np.linalg.norm(block, axis=1) > 2):
            margin = np.inf
        prior, best, runner = _prior_leaders(
            block, leaders[: len(keys)], threshold - margin
        )
        local = block @ block.T
        local_ids = np.empty(len(block), np.intp)
        for j, i in enumerate(positions):
            doc = docs[i]
            winner = prior[j]
            value = best[j]
            other = runner[j]
            if j:
                row = local[j, :j]
                k = row.argmax()
                if row[k] > value:
                    winner = local_ids[k]
                    other, value = value, row[k]
                    if value >= threshold - margin:
                        row[k] = -np.inf
                        other = max(other, row.max())
                else:
                    other = max(other, row[k])
            # SGEMM may round differently from the original matrix-vector
            # multiply. Replay borderline matches and near ties at the exact
            # original leader count, including leaders in this block.
            if keys and (
                (not columnar and np.asarray(doc["center"][name]).dtype != np.float32)
                or value >= threshold - margin
                and (value <= threshold + margin or other >= value - 2 * margin)
            ):
                labels.borderline = True
                exact = leaders[: len(keys)] @ doc["center"][name]
                winner = exact.argmax()
                value = exact[winner]
            if keys and value >= threshold:
                labels[doc["id"]] = keys[winner]
                # A follower is never a candidate for subsequent rows.
                local[j + 1 :, j] = -np.inf
            else:
                local_ids[j] = len(keys)
                leaders[len(keys)] = block[j]
                key = "doc:" + doc["id"]
                keys.append(key)
                labels[doc["id"]] = key


class _Leaders:
    """Per-space representatives, compact even when spaces rarely overlap."""

    def __init__(self, count, sample):
        self.ids = np.empty(count, dtype=np.intp)
        self.rows = (
            None
            if isinstance(sample, dict)
            else np.empty((count, len(sample)), dtype=np.float32)
        )
        self.postings = defaultdict(list)
        self.size = 0
        self.bounded = True

    def add(self, index, v):
        self.ids[self.size] = index
        if self.rows is None:
            for term, x in v.items():
                self.postings[term].append((index, x))
        else:
            self.rows[self.size] = v
            row = self.rows[self.size]
            if self.bounded and row @ row > 4:
                self.bounded = False
        self.size += 1

    def accumulate(self, v, weight, sums, mass, prior=None):
        ids = self.ids[: self.size]
        mass[ids] += weight
        if self.rows is None:
            for term, x in v.items():
                for i, y in self.postings.get(term, ()):
                    sums[i] += weight * x * y
        else:
            first = 0
            if prior is not None:
                first = len(prior)
                sums[ids[:first]] += weight * prior.astype(float)
            if first < self.size:
                sums[ids[first:]] += weight * (self.rows[first : self.size] @ v).astype(
                    float
                )


def _hybrid_scores(leaders, count, center, weights, prior):
    sums = np.zeros(count)
    mass = np.zeros(count)
    for name in center:
        if name in leaders:
            leaders[name].accumulate(
                center[name],
                weights[name] if weights else 1.0,
                sums,
                mass,
                prior.get(name),
            )
    return np.divide(sums, mass, where=mass > 0, out=np.full(count, -np.inf))


def _hybrid_clusters(docs, missing, labels, counts, options):
    keys = []
    leaders = {}
    weights = options.space_weights
    threshold = options.similarity
    margin = 0.0
    start = 0
    while start < len(missing):
        # Bound the sum of the per-space score tiles for a large hybrid catalog.
        width = sum(bank.size for bank in leaders.values() if bank.rows is not None)
        size = min(_CLUSTER_BLOCK, max(1, (4 << 20) // max(1, width)))
        positions = missing[start : start + size]
        centers = [docs[i]["center"] for i in positions]
        prior = [{} for _ in positions]
        for name, bank in leaders.items():
            if bank.rows is None or not bank.bounded:
                continue
            rows = [j for j, c in enumerate(centers) if name in c]
            if not rows:
                continue
            queries = np.stack([centers[j][name] for j in rows])
            if queries.dtype != np.float32 or np.any(
                np.linalg.norm(queries, axis=1) > 2
            ):
                continue
            scores = queries @ bank.rows[: bank.size].T
            for j, values in zip(rows, scores, strict=True):
                prior[j][name] = values
        for i, center, blocked in zip(positions, centers, prior, strict=True):
            doc_id = docs[i]["id"]
            if keys:
                scores = _hybrid_scores(leaders, len(keys), center, weights, blocked)
                best = scores.argmax()
                value = scores[best]
                if margin and value >= threshold - margin:
                    scores[best] = -np.inf
                    if (
                        value <= threshold + margin
                        or scores.max() >= value - 2 * margin
                    ):
                        labels.borderline = True
                        if blocked:
                            scores = _hybrid_scores(
                                leaders, len(keys), center, weights, {}
                            )
                            best = scores.argmax()
                            value = scores[best]
                if value >= threshold:
                    labels[doc_id] = keys[best]
                    continue
            for name in center:
                if name in counts:
                    v = center[name]
                    if name not in leaders:
                        leaders[name] = _Leaders(counts[name], v)
                        if not isinstance(v, dict):
                            margin = max(margin, 8 * len(v) * np.finfo(np.float32).eps)
                    leaders[name].add(len(keys), v)
            keys.append("doc:" + doc_id)
            labels[doc_id] = keys[-1]
        start += size


def clusters(docs, options):
    """Stable in document-ID order. Host groups take precedence over inferred ones."""
    tagged = _tagged_groups(docs, options)
    if tagged is not None:
        return tagged
    labels = _ClusterLabels()
    missing = []
    for i, doc in enumerate(docs):
        label = _host_group(doc, options)
        labels[doc["id"]] = label
        if label is None:
            missing.append(i)
    if not missing:
        return labels
    weights = options.space_weights
    spaces = getattr(getattr(docs, "_segment", None), "indexes", {})
    if len(spaces) == 1:
        name, index = next(iter(spaces.items()))
        space = (
            name
            if index.kind in ("dense", "multivector")
            and (not weights or name in weights)
            else None
        )
    else:
        space = single_space([docs[i]["center"] for i in missing], weights)
    if space:
        _dense_clusters(docs, missing, labels, space, options.similarity)
    else:
        counts = defaultdict(int)
        for i in missing:
            for name in docs[i]["center"]:
                if not weights or name in weights:
                    counts[name] += 1
        _hybrid_clusters(docs, missing, labels, counts, options)
    return labels


class InventoryGroups(Mapping):
    """Immutable labels and integer codes in the inventory's document order."""

    def __init__(self, groups):
        self._labels = groups
        # Historical lists contain the labels alone. Treat them conservatively
        # when a later exclusion could change a floating-point comparison.
        self.borderline = getattr(groups, "borderline", True)
        if isinstance(groups, _TaggedGroups):
            self._codes = groups.codes
            if len(groups) != len(groups.codes):
                self._codes = groups.codes[groups._rows]
            self.code_count = len(groups.labels)
            self._counts = np.bincount(self._codes, minlength=self.code_count)
            self.vocab = {
                label: i for i, label in enumerate(groups.labels) if self._counts[i]
            }
            self.cluster_count = len(self.vocab)
            return
        self.vocab = {}
        self._codes = np.fromiter(
            (
                self.vocab.setdefault(label, len(self.vocab))
                for label in groups.values()
            ),
            dtype=np.int32,
            count=len(groups),
        )
        self._codes.flags.writeable = False
        self._counts = np.bincount(self._codes)
        self.cluster_count = self.code_count = len(self.vocab)

    def __getitem__(self, key):
        return self._labels[key]

    def __iter__(self):
        return iter(self._labels)

    def __len__(self):
        return len(self._labels)

    def count(self, label):
        code = self.vocab.get(label)
        return 0 if code is None else int(self._counts[code])

    def codes_for(self, positions):
        return self._codes[positions]

    def aligned(self, docs):
        # A caller can reuse the mapping with a slice or a different direction.
        return (
            hasattr(docs, "_rows")
            and len(docs) == len(self)
            and (not self or docs[0]["id"] == next(iter(self)))
        )


class DeltaGroupMap(InventoryGroups):
    """Shared public labels with only excluded IDs and changed labels retained."""

    def __init__(self, base, public_docs, docs, dropped, patch):
        self._base = base
        self._drop = frozenset(dropped)
        self._patch = {i: group for i, _, group, _ in patch}
        # Both the base and the sorted exclusions follow document-ID order.
        # Locate a subset position by counting the preceding gaps in the base.
        self._gaps = public_docs.positions(dropped) - np.arange(len(dropped))
        changes = Counter(self._patch.values())
        changes.subtract(base[key] for key in dropped)
        changes.subtract(base[key] for key in self._patch)
        self._changes = changes
        self.cluster_count = base.cluster_count
        extra = {}
        for label, change in changes.items():
            old = base.count(label)
            self.cluster_count += int(old + change > 0) - int(old > 0)
            if not old and change > 0:
                extra[label] = base.code_count + len(extra)
        self.vocab = ChainMap(extra, base.vocab) if extra else base.vocab
        self.code_count = base.code_count + len(extra)
        if patch:
            self._positions = docs.positions(self._patch)
            self._overrides = np.array(
                [self.vocab[g] for g in self._patch.values()], np.int32
            )

    def __len__(self):
        return len(self._base) - len(self._drop)

    def __iter__(self):
        return (key for key in self._base if key not in self._drop)

    def __getitem__(self, key):
        if key in self._drop:
            raise KeyError(key)
        if key in self._patch:
            return self._patch[key]
        return self._base[key]

    def count(self, label):
        return self._base.count(label) + self._changes[label]

    def codes_for(self, positions):
        if len(self._gaps) == 1:
            base_pos = positions + (positions >= self._gaps[0])
        else:
            base_pos = positions + np.searchsorted(self._gaps, positions, side="right")
        codes = self._base.codes_for(base_pos)
        if self._patch:
            slots = np.searchsorted(self._positions, positions)
            np.minimum(slots, len(self._positions) - 1, out=slots)
            hit = self._positions[slots] == positions
            codes[hit] = self._overrides[slots[hit]]
        return codes


def _payload(db, app, key):
    row = db.execute(
        "SELECT payload FROM feed_inventories WHERE id=? AND app=?", (key, app)
    ).fetchone()
    return json.loads(zlib.decompress(row[0])) if row else None


def load_inventory(db, app: str, key: str) -> dict[str, tuple[int, str, float | None]]:
    """Reconstruct an app's historical labels, revisions and publication times."""
    chain = []
    seen = set()
    while key not in seen:
        seen.add(key)
        raw = _payload(db, app, key)
        if isinstance(raw, list):
            result = {i: (rev, group, born) for i, rev, group, born in raw}
            for delta in reversed(chain):
                for i in delta.get("drop", ()):
                    result.pop(i, None)
                for i, rev, group, born in delta.get("patch", ()):
                    result[i] = rev, group, born
            return result
        if not raw or not isinstance(raw, dict) or not raw.get("base"):
            raise ValueError("missing historical inventory")
        chain.append(raw)
        key = raw["base"]
    raise ValueError("cyclic historical inventory")


_cache_lock = Lock()


def _cached(db, app, cache, key):
    # A rollback or prune may have removed a previously cached snapshot.
    if (
        key in cache
        and db.execute(
            "SELECT 1 FROM feed_inventories WHERE id=? AND app=?", (key, app)
        ).fetchone()
    ):
        with _cache_lock:
            groups = cache.pop(key, None)
            if groups is not None:
                cache[key] = groups
                return groups
    return None


def _remember(cache, key, groups, limit, dependents=None, *, parent=None):
    with _cache_lock:
        # A concurrent draw may already have published this base. Keep its
        # dependent views, and never re-pin an evicted base via a late delta.
        if key in cache:
            return
        if parent is not None:
            bases, base_key = parent
            if bases.get(base_key) is not groups._base:
                return
        if len(cache) >= limit:
            old = cache.pop(next(iter(cache)))
            if dependents is not None:
                for k, view in list(dependents.items()):
                    if isinstance(view, DeltaGroupMap) and view._base is old:
                        dependents.pop(k, None)
        cache[key] = groups


def _inventory_row(doc, label):
    return [doc["id"], doc["revision"], label, doc.get("published")]


def _encode_rows(docs, labels):
    # Stream the legacy JSON list into zlib without building an N-row list.
    compressor = zlib.compressobj(level=1)
    blob = bytearray(compressor.compress(b"["))
    for start in range(0, len(docs), 2048):
        rows = [_inventory_row(d, labels[d["id"]]) for d in docs[start : start + 2048]]
        if start:
            blob.extend(compressor.compress(b","))
        blob.extend(compressor.compress(packed(rows)[1:-1].encode()))
    blob.extend(compressor.compress(b"]"))
    blob.extend(compressor.flush())
    return blob


def _needs_reclustering(base, dropped, hybrid):
    removed = Counter(base[key] for key in dropped)
    for key in dropped:
        group = base[key]
        if not group.startswith("doc:"):
            continue
        leader = group == "doc:" + key
        if leader and base.count(group) > removed[group]:
            return True
        # Near the cutoff or a tie, removing a singleton can change matvec
        # rounding. A hybrid subset can also switch to single-space scoring.
        if base.borderline and (leader or hybrid):
            return True
    return False


@dataclass
class _InventoryRow:
    key: str
    groups: InventoryGroups | None
    payload: bytes | None


class InventoryPlan:
    """Capture stored rows now, cluster offline and persist only a winning draw."""

    def __init__(
        self,
        db,
        app,
        docs,
        generation,
        options,
        cache,
        ids_digest=None,
        *,
        subsets=None,
        public_docs=None,
        dropped=(),
    ):
        self.app = app
        self.docs = docs
        self.base_docs = public_docs if public_docs is not None else docs
        self.options = options
        self.cache = cache
        self.subsets = subsets
        self.dropped = dropped
        self.pending = []
        segment = getattr(docs, "_segment", None)
        key = digest(
            [
                app,
                generation,
                options.space_weights,
                CLUSTER_VERSION,
                segment.vector_dtype if segment is not None else "float32",
                options.similarity,
                options.cluster_field,
                ids_digest or digest([d["id"] for d in docs]),
            ]
        )
        self.base = self._read(db, key, cache)
        self.delta = None
        if dropped:
            key = digest(["delta-v1", key, dropped])
            self.delta = self._read(db, key, subsets, self.base.groups)

    def _read(self, db, key, cache, base=None):
        groups = _cached(db, self.app, cache, key)
        if isinstance(groups, DeltaGroupMap) and groups._base is not base:
            groups = None
        payload = None
        if groups is None:
            row = db.execute(
                "SELECT payload FROM feed_inventories WHERE id=? AND app=?",
                (key, self.app),
            ).fetchone()
            if row is not None:
                payload = row[0]
        return _InventoryRow(key, groups, payload)

    def _complete(self):
        row = self.base
        if row.groups is not None:
            return row.groups
        if row.payload is None:
            labels = clusters(self.base_docs, self.options)
            if isinstance(labels, _TaggedGroups):
                labels = labels.detached()
            self.pending.append(
                (row.key, self.app, _encode_rows(self.base_docs, labels))
            )
        else:
            labels = {i: g for i, _, g, _ in loads(row.payload)}
        return InventoryGroups(labels)

    def resolve(self):
        self.base_groups = self._complete()
        row = self.delta
        if row is None:
            return self.base.key, self.base_groups
        if row.groups is not None:
            return row.key, row.groups
        if row.payload is None:
            patch = []
            hybrid = len(self.base_docs._segment.indexes) > 1
            if _needs_reclustering(self.base_groups, self.dropped, hybrid):
                fresh = clusters(self.docs, self.options)
                if not isinstance(fresh, _TaggedGroups):
                    patch = [
                        _inventory_row(d, fresh[d["id"]])
                        for d in self.docs
                        if fresh[d["id"]] != self.base_groups[d["id"]]
                    ]
            raw = {"base": self.base.key, "drop": self.dropped, "patch": patch}
            self.pending.append(
                (row.key, self.app, zlib.compress(packed(raw).encode(), level=1))
            )
        else:
            patch = loads(row.payload)["patch"]
        self.delta_groups = DeltaGroupMap(
            self.base_groups, self.base_docs, self.docs, self.dropped, patch
        )
        return row.key, self.delta_groups

    def required_keys(self):
        """Existing inventory keys that must survive until the decision commits."""

        def existing(row):
            if row is not None and (row.groups is not None or row.payload is not None):
                return row.key
            return None

        return existing(self.base), existing(self.delta)

    def persist(self, db):
        if self.pending:
            db.executemany(
                "INSERT OR IGNORE INTO feed_inventories VALUES (?,?,?)", self.pending
            )

    def publish(self):
        """Cache the resolved groups after the decision's writes succeed."""
        if self.base.groups is None:
            _remember(
                self.cache,
                self.base.key,
                self.base_groups,
                8 if self.subsets is not None else 32,
                self.subsets,
            )
        if self.delta is not None and self.delta.groups is None:
            _remember(
                self.subsets,
                self.delta.key,
                self.delta_groups,
                32,
                parent=(self.cache, self.base.key),
            )


def inventory(
    db,
    app,
    docs,
    generation,
    options,
    cache,
    ids_digest=None,
    *,
    subsets=None,
    readonly=False,
):
    """Return a complete inventory, optionally deferring its compressed insert."""
    plan = InventoryPlan(
        db, app, docs, generation, options, cache, ids_digest, subsets=subsets
    )
    key, groups = plan.resolve()
    if readonly:
        return key, groups, plan.pending[0][2] if plan.pending else None
    plan.persist(db)
    plan.publish()
    return key, groups


def history(db, app, actor, now):
    # A repeated $visible on the same token represents a single impression.
    seen = defaultdict(dict)
    interactions = 0
    consumed = set()
    for row in db.execute(
        """SELECT document_id,token,occurred,json_extract(body,'$.action')
            FROM events WHERE app=? AND actor=? AND effective=1 AND received<=? AND occurred<=?
            ORDER BY occurred""",
        (app, actor, now, now),
    ):
        doc, token, t, action = row
        if action == "$visible":
            seen[doc].setdefault(token, t)
        else:
            interactions += 1
            consumed.add(doc)
    return (
        {k: (len(v), max(v.values())) for k, v in seen.items()},
        interactions,
        consumed,
    )


def experiment(policy, app, actor, surface):
    exp = policy.get("experiment")
    if not exp:
        return None
    # Stable across requests and participants' changes in behaviour.
    p = int(digest([app, surface, exp["id"], actor])[:13], 16) / 2**52
    return {**exp, "arm": "control" if p < exp["control_fraction"] else "treatment"}


def prepare(
    history_state,
    first_feed,
    now,
    catalog,
    docs,
    groups,
    sources,
    weights,
    seeds,
    options,
    control,
    queries=(),
):
    seen, count, consumed = history_state
    recent = options.recent_seconds
    positives = {
        i: max(weights.get(i, 0), float(i in seeds))
        for i in (set(weights) | seeds) & sources
        if weights.get(i, 0) > 0 or i in seeds
    }
    # Never look up restricted historical content without current authorization.
    interests: dict[str, tuple[float, dict]] = {
        "query:" + str(i): (1.0, q) for i, q in enumerate(queries)
    }
    for i in sorted(positives):
        # A public onboarding topic can sit outside the feed's allowlist
        # and still carry an explicit interest shared with eligible items.
        if (
            options.space_weights
            and not options.space_weights.keys() & catalog[i]["center"].keys()
        ):
            continue
        g = groups.get(i) or _host_group(catalog[i], options) or "source:" + i
        if g not in interests or positives[i] > interests[g][0]:
            # Decode each profile center once, rather than per candidate.
            center = catalog[i]["center"]
            interests[g] = (
                positives[i],
                {
                    name: center[name]
                    for name in center
                    if not options.space_weights or name in options.space_weights
                },
            )
    past = [
        catalog[i]["center"]
        for i, (_, t) in seen.items()
        if i in sources and now - t <= recent
    ]
    info = {
        "eligible_count": len(docs),
        "eligible_clusters": groups.cluster_count
        if isinstance(groups, InventoryGroups)
        else len(set(groups.values())),
        "history_size": count,
        "seen_count": len(seen),
        "seeded": bool(seeds or queries),
        "interest_weights": {k: v[0] for k, v in interests.items()},
        "first_feed": first_feed,
        "cluster_version": CLUSTER_VERSION,
        "options": asdict(options),
    }
    return (
        info,
        Selection(groups, options, interests, seen, consumed, seeds, now, control),
        past,
    )


def interest_match(doc, selection: Selection) -> tuple[list[str], float | None]:
    group = selection.groups[doc["id"]]
    matches = []
    best = None
    if not selection.interests:
        return matches, best
    center = doc["center"]
    weights = selection.options.space_weights
    if len(selection.interests) > 1 and not isinstance(center, dict):
        center = {s: center[s] for s in center if not weights or s in weights}
    for g, (_, vector) in selection.interests.items():
        score = similarity(center, vector, weights)
        if group == g or (
            score is not None and score >= selection.options.interest_similarity
        ):
            matches.append(g)
        if score is not None and (best is None or score > best):
            best = score
    return matches, best


def annotate(pool, docs, selection: Selection, past=(), *, affinities=None):
    """Compute display evidence for only the shortlist."""
    if not pool:
        return
    options = selection.options
    if affinities is not None:
        groups = tuple(selection.interests)
        best_scores = np.max(affinities, axis=1)
        matched = affinities >= options.interest_similarity
    for i, (c, d) in enumerate(zip(pool, docs, strict=True)):
        doc = d["id"]
        n, last = selection.seen.get(doc, (0, None))
        born = d.get("published")
        group = selection.groups[doc]
        if affinities is None or np.isnan(best_scores[i]):
            matches, best = interest_match(d, selection)
        else:
            matches = [
                g
                for g, hit in zip(groups, matched[i], strict=True)
                if hit or g == group
            ]
            best = float(best_scores[i])
        c.update(
            cluster=group,
            exposures=n,
            last_visible=last,
            interacted=doc in selection.interacted,
            unseen=not n,
            published=born,
            recent=last is not None and selection.now - last <= options.recent_seconds,
            fresh=0 <= selection.now - born <= options.fresh_seconds
            if born is not None
            else None,
            interests=matches,
            interest_similarity=best,
            recent_similarity=None,
            unexpected=not matches if matches or best is not None else None,
        )
    if len(past):
        centers = [d["center"] for d in docs]
        space = single_space([*centers, *past], options.space_weights)
        if not space:
            for c, v in zip(pool, centers, strict=True):
                scores = (similarity(v, r, options.space_weights) for r in past)
                c["recent_similarity"] = max(
                    (x for x in scores if x is not None), default=None
                )
            return
        rows = np.stack([v[space] for v in centers])
        best = np.full(len(pool), -1.0)
        for start in range(0, len(past), 64):
            best = np.maximum(
                best,
                (rows @ np.stack([v[space] for v in past[start : start + 64]]).T).max(
                    axis=1
                ),
            )
        for c, score in zip(pool, best, strict=True):
            c["recent_similarity"] = min(1.0, float(score))


def _plausible_mask(pool, mask, utilities, min_choices=3, margin=0.25):
    """Exclude disliked items when possible and focus exploration on plausible rivals."""
    non_neg = [i for i in mask if pool[i]["prior"] >= 0]
    if non_neg:
        mask = non_neg
    if len(mask) <= min_choices:
        return mask
    best_u = max(utilities[i] for i in mask)
    if best_u <= 0:
        return mask
    close = [i for i in mask if utilities[i] >= best_u - margin]
    if len(close) >= min_choices:
        return close
    ranked = sorted(mask, key=lambda i: (-utilities[i], -pool[i]["prior"], i))
    keep = set(ranked[:min_choices])
    return [i for i in mask if i in keep]


def choose_mask(
    pool,
    remaining,
    used,
    previous,
    slots_left,
    wanted,
    selection: Selection,
    similarities,
    scores=None,
    has_familiar=True,
):
    """Every cluster gets a turn before a repeat. Within a round prefer fresh choices."""
    options = selection.options
    allowed = sorted(remaining)
    if options.diverse:
        low = min(used[pool[i]["cluster"]] for i in allowed)
        allowed = [i for i in allowed if used[pool[i]["cluster"]] == low]
        different = [i for i in allowed if pool[i]["cluster"] != previous]
        allowed = different or allowed
        # Different tags or leader assignments can still hide duplicate content.
        separated = [i for i in allowed if similarities[i] < options.similarity]
        allowed = separated or allowed
    new = [i for i in allowed if not selection.known(pool[i]["document_id"])]
    if options.prefer_unseen:
        allowed = new or [i for i in allowed if pool[i]["unseen"]] or allowed
    utilities = scores if scores is not None else [c["prior"] for c in pool]
    # Spend the discovery budget once familiar matches run out (when any existed),
    # or when the remaining positions are needed to meet it.
    familiar = [i for i in allowed if pool[i]["interests"]]
    if familiar and slots_left > wanted and options.exploration:
        return _plausible_mask(pool, familiar, utilities), "interest"
    if wanted and (slots_left <= wanted or has_familiar):
        novel = [i for i in new if pool[i]["unexpected"]]
        if novel:
            mmr = [
                utilities[i]
                - (0.20 * max(0.0, float(similarities[i])) if np.isfinite(similarities[i]) else 0.0)
                for i in range(len(pool))
            ]
            return _plausible_mask(pool, novel, mmr), "discovery"
    return _plausible_mask(pool, allowed, utilities), "rank"


def record_distances(slots, docs, options=Settings()):
    if len(slots) < 2:
        return
    scores = pair_scores(docs, options)
    for i, s in enumerate(slots[1:], 1):
        pairs = scores(i)[:i]
        sims = np.clip(pairs[np.isfinite(pairs)], -1, 1)
        s.update(
            comparable_pairs=len(sims),
            similarity_sum=float(sims.sum()),
            max_similarity=float(sims.max()) if len(sims) else None,
            adjacent_similarity=max(-1.0, min(1.0, float(pairs[-1])))
            if np.isfinite(pairs[-1])
            else None,
        )
