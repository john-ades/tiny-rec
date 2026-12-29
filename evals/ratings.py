"""Independent, chronological MovieLens check. Ratings are never logged as displays."""

import csv
import hashlib
import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import replace
from io import TextIOWrapper
from itertools import chain, groupby
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from simulations.history import STARS
from simulations.sources import SOURCES
from tiny_rec import engine, graph, retrieval
from tiny_rec.signals import Example

from .signals import compare


def _signal(refs):
    """Single-part nonnegative cosine with the signed blend from retrieval.score."""
    positives = [x * w for x, w in refs if w > 0]
    mass = max(1, sum(w for _, w in refs if w > 0))
    return {
        "similarity": max(x for x, _ in refs),
        "positive": 0.6 * max(positives, default=0) + 0.4 * sum(positives) / mass,
        "negative": min((x * w for x, w in refs if w < 0), default=0),
    }


def _examples(ratings, genres, decades, cut, end, *, timed=False):
    seen = defaultdict(lambda: deque(maxlen=20))
    total, high = Counter(), Counter()
    train = defaultdict(lambda: deque(maxlen=20))
    test = []
    skipped = Counter()
    for ts, block in groupby(ratings, key=lambda r: r[0]):
        if ts >= end:
            break
        # The entire timestamp must be scored before updating either history.
        batch = list(block)
        for _, actor, movie, stars in batch:
            signals = {}
            history = seen[actor]
            if history:
                signals["genre"] = _signal(
                    [
                        (
                            len(genres[movie] & genres[other])
                            / math.sqrt(len(genres[movie]) * len(genres[other])),
                            weight,
                        )
                        for other, weight in history
                    ]
                )
                years = [
                    (float(decades[movie] == decades[other]), weight)
                    for other, weight in history
                    if movie in decades and other in decades
                ]
                if years:
                    signals["decade"] = _signal(years)
            if total[movie]:
                signals["community"] = _signal(
                    [((high[movie] + 2) / (total[movie] + 4), 1.0)]
                )
            if not signals:
                skipped["training" if ts < cut else "later"] += 1
                continue
            prior = sum(s["positive"] + s["negative"] for s in signals.values()) / len(
                signals
            )
            row = Example(
                actor, [], {"signals": signals, "prior": prior}, int(stars >= 4)
            )
            # Retain the exact history available before this timestamp. Score
            # the graph only for examples that survive the per-reader cap.
            sample = (ts, actor, movie, tuple(history), row)
            if ts < cut:
                train[actor].append(sample)
            else:
                test.append(sample)
        for _, actor, movie, stars in batch:
            if STARS[stars]:
                seen[actor].append((movie, STARS[stars]))
            total[movie] += 1
            high[movie] += stars >= 4
    earlier = sorted((p for hist in train.values() for p in hist), key=lambda p: p[0])
    if timed:
        return earlier, test, dict(skipped)
    return [r[-1] for r in earlier], [r[-1] for r in test], dict(skipped)


def _with_graph(samples, genres, decades, tags):
    """Walk the movie graph as of each rating, never including same-second tags."""
    ids = tuple(sorted(genres))
    n = len(ids)
    # All movies are eligible. Only movie vertices enter the quartile, exactly
    # as in catalog serving. Hubs remain traversable, unpublished vertices.
    segment = SimpleNamespace(
        ids=ids,
        n=n,
        id_to_row={m: i for i, m in enumerate(ids)},
        public_mask=np.ones(n, bool),
        public_rows=np.arange(n, dtype=np.int32),
        graph_rows={},
        vector_dtype="float32",
    )
    docs = engine.CatalogDocSequence(segment, segment.public_rows)
    edges = [
        (movie, "genre:" + genre, 0.45, 0.45)
        for movie in ids
        for genre in sorted(genres[movie])
    ]
    edges.extend((m, f"decade:{d}", 0.25, 0.25) for m, d in decades.items())
    pending = deque(
        sorted(
            (int(t["timestamp"]), t["movieId"], "tag:" + tag)
            for t in tags
            if len(tag := " ".join(t["tag"].lower().split())) >= 2
        )
    )
    active = set()
    index = None
    for (ts, _), batch in groupby(samples, key=lambda r: (r[0], r[1])):
        while pending and pending[0][0] < ts:
            _, movie, tag = pending.popleft()
            if (movie, tag) not in active:
                active.add((movie, tag))
                edges.append((movie, tag, 1.0, 1.0))
                index = None
        if index is None:
            index = graph._build(segment, "graph", edges, set())
        rows = list(batch)
        refs = [(("vertex", key), w) for key, w in rows[0][3]]
        signal = retrieval.score_graph(docs, None, refs, index, sparse=True)
        positions = [segment.id_to_row[r[2]] for r in rows]
        evidence = retrieval.evidence(positions, {"graph": signal})
        for pos, (*_, sample) in zip(positions, rows, strict=True):
            # Keep the baseline prior fixed: the graph ablation must not
            # retain graph information through the VW prior feature.
            candidate = sample.candidate
            features = candidate["signals"] | evidence[pos]
            yield replace(sample, candidate=dict(candidate, signals=features))


def run(path, split):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES["movies"][1]:
        raise ValueError("Expected the pinned MovieLens Latest Small ZIP")

    with ZipFile(path) as archive:

        def read(table):
            with TextIOWrapper(
                archive.open(f"ml-latest-small/{table}.csv"), encoding="utf-8-sig"
            ) as f:
                return list(csv.DictReader(f))

        ratings = sorted(
            (int(r["timestamp"]), r["userId"], r["movieId"], float(r["rating"]))
            for r in read("ratings")
        )
        movies = read("movies")
        tags = read("tags")
    genres = {m["movieId"]: set(m["genres"].split("|")) for m in movies}
    decades = {
        m["movieId"]: int(year[1]) // 10
        for m in movies
        if (year := re.search(r"\((\d{4})\)$", m["title"].strip()))
    }
    validation, test = (ratings[int(len(ratings) * q)][0] for q in (0.6, 0.8))
    cut, end = (
        (validation, test) if split == "validation" else (test, ratings[-1][0] + 1)
    )
    early, late, skipped = _examples(ratings, genres, decades, cut, end, timed=True)
    train, later = [r[-1] for r in early], [r[-1] for r in late]
    augmented = list(_with_graph(chain(early, late), genres, decades, tags))
    baseline = compare(train, later)
    with_graph = compare(
        augmented[: len(train)], augmented[len(train) :], detailed_ablations=True
    )
    # Removing the added signal reproduces the three-space baseline on the
    # same held-out observations, including the paired actor bootstrap.
    ablation = with_graph["without_space"]["graph"]
    if ablation["log_loss"] != baseline["models"]["signals"]["log_loss"]:
        raise ValueError("Graph ablation changed the rating baseline")
    with_graph["vs_baseline_signals"] = {
        k: ablation[k]
        for k in (
            "log_loss",
            "brier",
            "pr_auc_ap",
            "loss_minus_signals",
            "actor_bootstrap_95",
            "actors_worse_with_signals",
        )
    }
    readers = {r.actor for r in train}
    return {
        "target": "MovieLens rating >= 4 among rated movies",
        "split": split,
        "cut": cut,
        "end": end,
        "train": len(train),
        "test": len(later),
        "train_actors": len(readers),
        "test_actors": len({r.actor for r in later}),
        "returning": sum(r.actor in readers for r in later),
        "unscored": skipped,
        **baseline,
        "with_graph": with_graph,
    }
