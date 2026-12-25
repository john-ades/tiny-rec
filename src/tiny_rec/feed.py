"""Decision-time semantic inventory, exposure history and selection constraints."""

import json
import math
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from .store import digest, packed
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

    groups: dict[str, str]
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

    def scores(i):
        vals = [similarity(c, centers[i], options.space_weights) for c in centers]
        return np.array([v if v is not None else -np.inf for v in vals])

    return scores


def _host_group(doc, options):
    value = doc["metadata"].get(options.cluster_field)
    return "tag:" + value if isinstance(value, str) and value else None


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

    def add(self, index, v):
        self.ids[self.size] = index
        if self.rows is None:
            for term, x in v.items():
                self.postings[term].append((index, x))
        else:
            self.rows[self.size] = v
        self.size += 1

    def accumulate(self, v, weight, sums, mass):
        ids = self.ids[: self.size]
        mass[ids] += weight
        if self.rows is None:
            for term, x in v.items():
                for i, y in self.postings.get(term, ()):
                    sums[i] += weight * x * y
        else:
            sums[ids] += weight * (self.rows[: self.size] @ v).astype(float)


def clusters(docs, options):
    """Stable in document-ID order. Host groups take precedence over inferred ones."""
    labels = {d["id"]: _host_group(d, options) for d in docs}
    missing = [d for d in docs if labels[d["id"]] is None]
    if not missing:
        return labels
    weights = options.space_weights
    space = single_space([d["center"] for d in missing], weights)
    counts = defaultdict(int)
    for d in missing:
        for name in d["center"]:
            if not weights or name in weights:
                counts[name] += 1
    leaders = {}
    keys = []
    for d in missing:
        center = d["center"]
        if keys:
            if space:
                rows = leaders[space].rows
                assert rows is not None
                scores = rows[: len(keys)] @ center[space]
            else:
                sums = np.zeros(len(keys))
                mass = np.zeros(len(keys))
                for name, v in center.items():
                    if name in leaders:
                        leaders[name].accumulate(
                            v, weights[name] if weights else 1.0, sums, mass
                        )
                scores = np.divide(
                    sums, mass, where=mass > 0, out=np.full(len(keys), -np.inf)
                )
            best = int(scores.argmax())
            if scores[best] >= options.similarity:
                labels[d["id"]] = keys[best]
                continue
        for name, v in center.items():
            if name in counts:
                if name not in leaders:
                    leaders[name] = _Leaders(counts[name], v)
                leaders[name].add(len(keys), v)
        keys.append("doc:" + d["id"])
        labels[d["id"]] = keys[-1]
    return labels


def inventory(db, app, docs, generation, options, cache, ids_digest=None):
    # One immutable, compressed inventory per eligible set, reused across users.
    key = digest(
        [
            app,
            generation,
            options.space_weights,
            CLUSTER_VERSION,
            options.similarity,
            options.cluster_field,
            ids_digest or digest([d["id"] for d in docs]),
        ]
    )
    # A caller may have rolled back a prior decision. Check for its snapshot
    # before reusing a process-local cache entry.
    if (
        key in cache
        and db.execute("SELECT 1 FROM feed_inventories WHERE id=?", (key,)).fetchone()
    ):
        return key, cache[key]
    prev = db.execute(
        "SELECT payload FROM feed_inventories WHERE id=?", (key,)
    ).fetchone()
    if prev:
        groups = {i: g for i, _, g, _ in json.loads(zlib.decompress(prev[0]))}
    else:
        groups = clusters(docs, options)
        rows = [
            [d["id"], d["revision"], groups[d["id"]], d.get("published")] for d in docs
        ]
        db.execute(
            "INSERT INTO feed_inventories VALUES (?,?,?)",
            (key, app, zlib.compress(packed(rows).encode(), level=1)),
        )
    if len(cache) >= 4:
        cache.pop(next(iter(cache)))
    cache[key] = groups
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
    db,
    app,
    actor,
    surface,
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
    seen, count, consumed = history(db, app, actor, now)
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
            interests[g] = (positives[i], catalog[i]["center"])
    past = [
        catalog[i]["center"]
        for i, (_, t) in seen.items()
        if i in sources and now - t <= recent
    ]
    info = {
        "eligible_count": len(docs),
        "eligible_clusters": len(set(groups.values())),
        "history_size": count,
        "seen_count": len(seen),
        "seeded": bool(seeds or queries),
        "interest_weights": {k: v[0] for k, v in interests.items()},
        "first_feed": not db.execute(
            "SELECT 1 FROM decisions WHERE app=? AND actor=? AND surface=? LIMIT 1",
            (app, actor, surface),
        ).fetchone(),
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
    for g, (_, vector) in selection.interests.items():
        score = similarity(doc["center"], vector, selection.options.space_weights)
        if group == g or (
            score is not None and score >= selection.options.interest_similarity
        ):
            matches.append(g)
        if score is not None and (best is None or score > best):
            best = score
    return matches, best


def annotate(pool, docs, selection: Selection, past=()):
    """Compute display evidence for only the shortlist."""
    if not pool:
        return
    options = selection.options
    for c, d in zip(pool, docs, strict=True):
        doc = d["id"]
        n, last = selection.seen.get(doc, (0, None))
        born = d.get("published")
        matches, best = interest_match(d, selection)
        c.update(
            cluster=selection.groups[doc],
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
