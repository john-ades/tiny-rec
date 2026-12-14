"""Independent, chronological MovieLens check. Ratings are never logged as displays."""

import csv
import hashlib
import math
import re
from collections import Counter, defaultdict, deque
from io import TextIOWrapper
from itertools import groupby
from zipfile import ZipFile

from simulations.history import STARS
from simulations.sources import SOURCES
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


def _examples(ratings, genres, decades, cut, end):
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
            if ts < cut:
                train[actor].append((ts, row))
            else:
                test.append(row)
        for _, actor, movie, stars in batch:
            if STARS[stars]:
                seen[actor].append((movie, STARS[stars]))
            total[movie] += 1
            high[movie] += stars >= 4
    earlier = sorted((p for hist in train.values() for p in hist), key=lambda p: p[0])
    return [row for _, row in earlier], test, dict(skipped)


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
    train, later, skipped = _examples(ratings, genres, decades, cut, end)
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
        **compare(train, later),
    }
