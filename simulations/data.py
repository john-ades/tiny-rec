"""Shared simulation data model, source cache, recipe and restaurant adapters."""

import csv
import hashlib
import json
import os
import re
import ssl
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from io import BytesIO
from math import sqrt
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile


def words(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    return re.findall(
        r"[^\W_]+", "".join(c for c in folded if not unicodedata.combining(c))
    )


# Only structural fields become graph entities. Audience hashes, measurements
# and broad filters such as meal type remain in the existing numeric spaces.
ENTITY_WEIGHTS = {
    "artist": 1.4,
    "author": 1.1,
    "tag": 1.0,
    "list": 0.85,
    "culture": 0.9,
    "city": 0.9,
    "make": 1.1,
    "tool": 1.3,
    "term": 0.8,
    "album": 1.3,
    "composer": 1.0,
    "skill": 1.0,
    "genre": 0.4,
}


def _entities(row):
    for feature in sorted(row["features"]):
        kind, _, value = feature.partition("/")
        if value and kind in ENTITY_WEIGHTS:
            yield kind, value
    details = row.get("details", {})
    yield "author", details.get("author")
    yield "album", details.get("facts", {}).get("Album")
    for section, kind in (
        ("Composers", "composer"),
        ("Tags", "tag"),
        ("Skills", "skill"),
    ):
        for value in details.get(section, ()):
            yield kind, value
    if row.get("labels"):
        yield "genre", row["labels"][0]


@dataclass
class Dataset:
    items: dict[str, dict]
    users: dict[str, dict]
    ratings: list[tuple[str, str, int]]
    questions: dict[str, list[str]]
    weights: dict[int | float, float]
    photo_urls: dict[str, str] = field(default_factory=dict)
    exact_titles: bool = False
    document_revision: int = 1

    def __post_init__(self):
        # A small collaborative component alongside the much stronger content
        # features. Keep each item's total co-rater vector norm bounded.
        raters = defaultdict(dict)
        for user, doc, rating in self.ratings:
            raters[doc]["rater/" + user] = self.weights[rating]
        for doc, signals in raters.items():
            scale = sqrt(len(signals))
            self.items[doc]["features"].update(
                {k: v / scale for k, v in signals.items()}
            )
        keys = sorted({k for item in self.items.values() for k in item["features"]})
        self.audience = [k for k in keys if k.startswith(("rater/", "audience/"))]
        self.content = [k for k in keys if not k.startswith(("rater/", "audience/"))]
        self.bridge_labels = {doc: row["name"] for doc, row in self.items.items()}
        self.doc_edges: dict[str, list[dict]] = {}
        self.graph_edges: list[dict] = []
        for doc, row in self.items.items():
            edges = {}
            for kind, value in _entities(row):
                if not value:
                    continue
                name = str(value).strip()
                if not name or name in ("Unknown artist", "Unspecified"):
                    continue
                hub = f"{kind}:{name.lower() if kind == 'tag' else name}"
                label = {
                    "author": f"Chef {name}",
                    "tag": f"#{name}",
                    "list": f"Playlist · {name}",
                    "album": f"Album · {name}",
                    "term": name.title(),
                }.get(kind, name)
                self.bridge_labels.setdefault(hub, label)
                edges[hub] = {
                    "relation": kind,
                    "target_id": hub,
                    "weight": ENTITY_WEIGHTS[kind],
                }
            for other in row.get("related_ids", ()):
                if other in self.items and other != doc:
                    edges[other] = {"relation": "co_visit", "target_id": other}
            # Stable order keeps inline document fingerprints valid on restart.
            self.doc_edges[doc] = [edges[k] for k in sorted(edges)]
            self.graph_edges.extend(
                {"source_id": doc, **edge} for edge in self.doc_edges[doc]
            )

    def vector(self, features):
        return {
            "space_id": "content-v1",
            "vector": [features.get(k, 0) for k in self.content],
        }

    def parts(self, features):
        parts = [{"name": "content", **self.vector(features)}]
        audience = [features.get(k, 0) for k in self.audience]
        if any(audience):
            parts.append(
                {"name": "audience", "space_id": "audience-v1", "vector": audience}
            )
        return parts

    def matches(self, query):
        terms = words(query)
        if query.strip() and not terms:
            return []
        if self.exact_titles and len(terms) > 1:
            exact = [
                doc for doc, row in self.items.items() if words(row["name"]) == terms
            ]
            if exact:
                return exact
        return [
            doc
            for doc, item in self.items.items()
            if all(term in item["search"] for term in terms)
        ]


def recipes(rows):
    items, users, ratings = {}, {}, []
    cuisines, meals = Counter(), Counter()
    for row in rows:
        doc = str(row["id"])
        cuisine = row["cuisine"]
        types = ["Snack" if m == "Snacks" else m for m in row["mealType"]]
        cuisines.update([cuisine])
        meals.update(types)
        author = str(row["userId"])
        users.setdefault("author/" + author, {"published": []})["published"].append(doc)
        tags = row["tags"]
        total = row["prepTimeMinutes"] + row["cookTimeMinutes"]
        features = {cuisine: 3, **dict.fromkeys(types, 2)}
        features.update({"tag/" + tag.lower(): 1 for tag in tags})
        features["difficulty/" + row["difficulty"]] = 0.7
        ingredients = row["ingredients"]
        features.update(
            {
                "food/" + word: 0.45
                for word in words(" ".join(ingredients))
                if len(word) > 3
            }
        )
        items[doc] = {
            "name": row["name"],
            "labels": [cuisine, *types],
            "meta": f"{total} min",
            "rating": row["rating"],
            "reviews": row["reviewCount"],
            "search": " ".join(
                words(
                    " ".join(
                        [
                            row["name"],
                            cuisine,
                            *types,
                            *tags,
                            *ingredients,
                            row["difficulty"],
                        ]
                    )
                )
            ),
            "features": features,
            "details": {
                "facts": {
                    "Prep": f"{row['prepTimeMinutes']} min",
                    "Cook": f"{row['cookTimeMinutes']} min",
                    "Serves": row["servings"],
                    "Per serving": f"{row['caloriesPerServing']} kcal",
                    "Difficulty": row["difficulty"],
                },
                "Ingredients": ingredients,
                "Directions": row["instructions"],
                "Tags": tags,
                "author": author,
            },
        }
        # DummyJSON has no individual reviews. Fictional tasters are separate
        # from both source authors and local accounts, even in the event ledger.
        for label in [cuisine, *types]:
            actor = "synthetic/" + label
            users[actor] = {"likes": label}
            ratings.append((actor, doc, 5 if label == cuisine else 4))
    return Dataset(
        items,
        users,
        ratings,
        {
            "Which cuisines do you like?": [k for k, _ in cuisines.most_common()],
            "What do you like to make?": [k for k, _ in meals.most_common()],
        },
        {1: -1, 2: -0.5, 3: 0, 4: 0.65, 5: 1},
    )


def clean(value):
    value = value.strip().replace("_", " ")
    if "Ã" in value:
        try:
            return value.encode("latin1").decode()
        except UnicodeDecodeError:
            pass
    return "" if value == "?" else value


def city(value):
    name = clean(value).title()
    if name.lower() in ("slp", "s.l.p.", "s.l.p", "san luis potos", "san luis potosi"):
        return "San Luis Potosí"
    if "Victoria" in name:
        return "Ciudad Victoria"
    return name


def restaurants(raw):
    with ZipFile(BytesIO(raw)) as archive:

        def read(name):
            return csv.DictReader(
                archive.read(name + ".csv").decode("latin1").splitlines()
            )

        def group(name, column, key="placeID"):
            values = defaultdict(list)
            for row in read(name):
                values[row[key]].append(clean(row[column]))
            return values

        cuisines = group("chefmozcuisine", "Rcuisine")
        payments = group("chefmozaccepts", "Rpayment")
        parking = group("chefmozparking", "parking_lot")
        hours = defaultdict(list)
        for row in read("chefmozhours4"):
            days = (
                "Mon–Fri" if row["days"].startswith("Mon") else row["days"].strip(";")
            )
            hours[row["placeID"]].append(
                days + " " + row["hours"].strip(";").replace(";", " / ")
            )

        likes = group("usercuisine", "Rcuisine", "userID")
        methods = group("userpayment", "Upayment", "userID")
        users = {
            r["userID"]: {
                "budget": clean(r["budget"]),
                "cuisines": likes[r["userID"]],
                "payments": methods[r["userID"]],
            }
            for r in read("userprofile")
        }
        scores = defaultdict(list)
        ratings = []
        for row in read("rating_final"):
            doc = row["placeID"]
            user = row["userID"]
            values = tuple(
                int(row[k]) for k in ("rating", "food_rating", "service_rating")
            )
            scores[doc].append(values)
            users[user].setdefault("ratings", {})[doc] = values
            ratings.append((user, doc, values[0]))

        items = {}
        categories = Counter()
        prices = {"low": "$", "medium": "$$", "high": "$$$"}
        for row in read("geoplaces2"):
            doc = row["placeID"]
            name = clean(row["name"])
            if name.islower() or name.isupper():
                name = name.title()
            else:
                name = name[:1].upper() + name[1:]
            location = city(row["city"])
            price = prices[row["price"]]
            labels = cuisines[doc]
            categories.update(labels)
            features: dict[str, float] = dict.fromkeys(labels, 3)
            features[price] = 2
            if location:
                features["city/" + location] = 1
            features["ambience/" + row["Rambience"]] = 0.75
            features["bar/" + row["alcohol"]] = 0.75
            overall, food, service = (
                round(mean(col), 2) for col in zip(*scores[doc], strict=True)
            )
            address = ", ".join(
                filter(None, [clean(row["address"]), location, clean(row["state"])])
            )
            facts = {
                "Food": f"{food:g} / 2",
                "Service": f"{service:g} / 2",
                "Ambience": {"familiar": "Family", "quiet": "Quiet"}[row["Rambience"]],
                "Dress": clean(row["dress_code"]).title(),
                "Drinks": clean(row["alcohol"]).title(),
                "Parking": ", ".join(parking[doc]).title(),
            }
            items[doc] = {
                "name": name,
                "labels": labels or ["Restaurant"],
                "meta": price,
                "location": location,
                "rating": overall,
                "reviews": len(scores[doc]),
                "features": features,
                "search": " ".join(
                    words(
                        " ".join(
                            [
                                name,
                                *labels,
                                address,
                                row["price"],
                                *facts.values(),
                                *payments[doc],
                            ]
                        )
                    )
                ),
                "details": {
                    "facts": facts,
                    "Address": [address] if address else [],
                    "Hours": hours[doc],
                    "Payment": payments[doc],
                },
            }
    return Dataset(
        items,
        users,
        ratings,
        {
            "What do you like to eat?": [k for k, _ in categories.most_common()],
            "What’s your usual budget?": list(prices.values()),
        },
        {0: -1, 1: 0, 2: 1},
    )


@cache
def download_context():
    context = ssl.create_default_context()
    # Some Python distributions ship a smaller root set than the OS browser.
    # Supplement it with the checkout's current CA bundle when available.
    if not os.getenv("SSL_CERT_FILE") and not os.getenv("SSL_CERT_DIR"):
        try:
            import certifi
        except ImportError:
            pass
        else:
            context.load_verify_locations(cafile=certifi.where())
    return context


def download(path: Path, url: str, checksum: str = "", *, timeout=90):
    if path.exists() and not checksum:
        return
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(
            Request(url, headers={"User-Agent": "TinyRecSimulations/1.0"}),
            timeout=timeout,
            context=download_context(),
        ) as response:
            data = response.read()
    if checksum and hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(
            f"Unexpected source snapshot for {path}. Check {url} before importing."
        )
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(data)
        Path(temp.name).replace(path)
    return data


def load(root: Path, *, movielens=False, ebnerd=None):
    from .sources import extras

    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw = download(
        root / "recipes.json",
        "https://dummyjson.com/recipes?limit=0",
        "2ed75d73cf1621202305b832827dbc66e39f29f943d59a444bb3a02def39be01",
    )
    places = download(
        root / "uci.zip",
        "https://archive.ics.uci.edu/static/public/232/restaurant+consumer+data.zip",
        "dc61ec3779db8d3bd2cde8d65abf87dc07e9b22ae94f9b9ad6375d57f627e333",
    )
    assert raw and places
    dishes = recipes(json.loads(raw)["recipes"])
    photos = root / "photos"
    photos.mkdir(exist_ok=True)

    def fetch(doc):
        try:
            download(
                photos / f"{doc}.webp",
                f"https://cdn.dummyjson.com/recipe-images/{doc}.webp",
            )
        except OSError:
            print(f"Using illustration for recipe {doc}", flush=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, dishes.items))
    return {
        "recipes": dishes,
        "restaurants": restaurants(places),
        **extras(root, movielens, ebnerd),
    }
