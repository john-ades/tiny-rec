"""Hosts with observed source activity. No backfilled Tiny Rec impressions."""

import csv
import hashlib
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from io import BytesIO, TextIOWrapper
from math import sqrt
from statistics import mean, median
from xml.etree import ElementTree
from zipfile import ZipFile

from .catalogs import BINARY, choices, item
from .data import Dataset

STARS = {v / 2: (v - 6) / (5 if v <= 6 else 4) for v in range(1, 11)}


def observed(items, users, questions, weights=BINARY):
    # Signed feature hashing bounds the width even for thousands of visitors.
    # Source histories remain in the host. A purchase or a click is not a rating.
    signals = defaultdict(Counter)
    for uid, user in users.items():
        key = hashlib.sha256(str(uid).encode()).digest()
        axis = f"audience/{key[0] % 64}"
        sign = 1 if key[1] % 2 else -1
        for doc, value in user["signals"].items():
            if doc in items:
                signals[doc][axis] += sign * max(-1, min(1, value))
    for doc, vector in signals.items():
        norm = sqrt(sum(x * x for x in vector.values())) or 1
        items[doc]["features"].update({k: v / norm for k, v in vector.items() if v})
    return Dataset(items, users, [], questions, weights)


def music(path):
    users: dict = defaultdict(lambda: {"purchases": [], "signals": Counter()})
    items = {}
    playlists = defaultdict(set)
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        for doc, name in db.execute(
            "SELECT TrackId, Name FROM PlaylistTrack JOIN Playlist USING(PlaylistId)"
        ):
            playlists[doc].add(name)
        for uid, invoice, date, doc, quantity in db.execute(
            "SELECT CustomerId, InvoiceId, InvoiceDate, TrackId, Quantity FROM Invoice JOIN InvoiceLine USING(InvoiceId)"
        ):
            users[uid]["purchases"].append((invoice, date, str(doc), quantity))
            users[uid]["signals"][str(doc)] += quantity
        for doc, name, genre, artist, album, composer, ms, price in db.execute("""
            SELECT TrackId, t.Name, g.Name, a.Name, Title, Composer, Milliseconds, UnitPrice
            FROM Track t JOIN Album USING(AlbumId) JOIN Artist a USING(ArtistId)
            JOIN Genre g USING(GenreId) ORDER BY TrackId"""):
            duration = f"{ms // 60000}:{ms // 1000 % 60:02}"
            length = (
                "Under 3 min"
                if ms < 180000
                else "3–5 min"
                if ms <= 300000
                else "Over 5 min"
            )
            features = {
                genre: 3,
                length: 1.9,
                "artist/" + artist: 2,
                **{"list/" + p: 0.7 for p in playlists[doc]},
            }
            items[str(doc)] = item(
                name,
                [genre, length],
                duration,
                {
                    "Artist": artist,
                    "Album": album,
                    "Duration": duration,
                    "Price": f"${price:.2f}",
                },
                features,
                subtitle=artist,
                group=artist,
                Composers=[composer] if composer else [],
                Playlists=sorted(playlists[doc]),
            )
    return observed(
        items,
        users,
        {
            "Which genres do you like?": choices(items, limit=25),
            "How long should a track be?": choices(items, 1),
        },
    )


def classify(text, rules, fallback):
    return next(
        (
            label
            for label, pattern in rules.items()
            if re.search(pattern, text, re.IGNORECASE)
        ),
        fallback,
    )


def web(archive: ZipFile):
    users, pages = {}, {}
    visits = Counter()
    related = defaultdict(Counter)
    for split in ("data", "test"):
        for row in csv.reader(
            TextIOWrapper(archive.open("anonymous-msweb." + split), encoding="latin1")
        ):
            if row[0] == "A":
                pages[row[1]] = row[3:5]
            elif row[0] == "C":
                session = {}
                users[split + "/" + row[1]] = {"signals": session}
            elif row[0] == "V":
                session[row[1]] = 1
                visits[row[1]] += 1
    for u in users.values():
        for doc in u["signals"]:
            related[doc].update(other for other in u["signals"] if other != doc)
    rules = {
        "Support": r"support|supprt|knowledge base|faq|troubleshoot",
        "Development": r"develop|visual|activex|java|sdk|program|source|tools|builder|sql",
        "Office": r"office|excel|word|powerpoint|access|outlook|publisher|project|schedule",
        "Windows": r"windows|nt |win95|desktop|hardware|driver",
        "Entertainment": r"games?|music|golf|multimedia|sports|entertainment|kids|arcade",
        "Internet": r"internet|explorer|online|web|search|msn|download|netmeeting",
        "Business": r"company|business|partner|enterprise|server|corporat|financial|commerce|consult",
        "Learning": r"education|learning|training|reference|books|encarta|library|university|museum",
        "News": r"news|magazine|press|events|conference",
    }
    items = {}
    for doc, (name, path) in pages.items():
        category = classify(name + " " + path, rules, "More & regions")
        reach = (
            "Popular"
            if visits[doc] >= 500
            else "Niche"
            if visits[doc] < 50
            else "Mid-sized"
        )
        related_ids = [k for k, _ in related[doc].most_common(5)]
        items[doc] = item(
            name,
            [category, reach],
            f"{visits[doc]:,} visits",
            {"Section ID": doc, "Path": path, "Visitors": visits[doc]},
            {category: 3, reach: 2},
            subtitle=path,
            group=doc,
            **{"Often visited together": [pages[k][0] for k in related_ids]},
        )
        # Preserve the exact section IDs even when two page names coincide.
        items[doc]["related_ids"] = related_ids
    return observed(
        items,
        users,
        {
            "What would you browse?": choices(items),
            "Which audiences interest you?": choices(items, 1),
        },
    )


def transactions(archive: ZipFile):
    # The first 25k worksheet lines are sufficient for this demo. Stream cells
    # by column, preserving gaps left by absent customer IDs and descriptions.
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(BytesIO(archive.read("Online Retail.xlsx"))) as workbook:
        table = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
        strings = ["".join(node.itertext()) for node in table]
        with workbook.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ElementTree.iterparse(stream):
                if row.tag != ns + "row":
                    continue
                cells = {}
                for cell in row:
                    value = cell.findtext(ns + "v")
                    if value:
                        cells[cell.attrib["r"][0]] = (
                            strings[int(value)] if cell.get("t") == "s" else value
                        )
                row.clear()
                if all(k in cells for k in "ABCDEFG") and cells["A"] != "InvoiceNo":
                    yield tuple(cells[k] for k in "ABCDEFG")


def retail(rows):
    users: dict = defaultdict(lambda: {"orders": [], "signals": Counter()})
    names, prices, sold, cancelled = {}, defaultdict(list), Counter(), Counter()
    for invoice, doc, name, count, date, price, uid in rows:
        if not re.fullmatch(r"\d{5}[A-Za-z]*", doc) or float(price) <= 0:
            continue
        quantity = int(float(count))
        if invoice.startswith("C") or quantity < 0:
            quantity = -abs(quantity)
            cancelled[doc] -= quantity
        else:
            names[doc] = name.strip().title()
            prices[doc].append(float(price))
            sold[doc] += quantity
        users[uid]["signals"][doc] += quantity
        users[uid]["orders"].append((invoice, date, doc, quantity, float(price)))
    rules = {
        "Holiday": r"christmas|xmas|santa|reindeer|snow|holly|festive|noel",
        "Bags": r"bag|purse|wallet|tote",
        "Kitchen": r"mug|cup|cake|kitchen|bowl|plate|tea|coffee|baking|dish|spoon",
        "Lighting": r"lantern|candle|light|lamp",
        "Stationery": r"card|note|pen|paper|diary|sticker|pencil",
        "Storage": r"box|tin |jar|basket|hook|cabinet|drawer",
        "Toys": r"toy|game|doll|puzzle|children",
        "Decor": r"heart|frame|hanging|sign|ornament|mirror|clock|garland|decoration",
    }
    items = {}
    for doc, _ in sold.most_common(250):
        price = median(prices[doc])
        category = classify(names[doc], rules, "Gifts")
        budget = "Under £2" if price < 2 else "£2–£5" if price <= 5 else "Over £5"
        features = {category: 3, budget: 2}
        features.update({"term/" + k: 0.75 for k in names[doc].split() if len(k) >= 4})
        items[doc] = item(
            names[doc],
            [category, budget],
            f"£{price:.2f}",
            {
                "SKU": doc,
                "Units ordered": sold[doc],
                "Units cancelled": cancelled[doc],
                "Net units": sold[doc] - cancelled[doc],
            },
            features,
            group=doc,
            Pricing=[
                "Median unit price across positive invoices in the historical sample."
            ],
        )
    return observed(
        items,
        users,
        {
            "What are you looking for?": choices(items),
            "What’s your budget per item?": choices(items, 1),
        },
    )


def movies(archive: ZipFile):
    def rows(name):
        return csv.DictReader(
            TextIOWrapper(
                archive.open(f"ml-latest-small/{name}.csv"), encoding="utf-8-sig"
            )
        )

    users: dict = defaultdict(lambda: {"ratings": [], "signals": {}, "tags": []})
    scores, tags = defaultdict(list), defaultdict(Counter)
    for r in rows("ratings"):
        doc, value = r["movieId"], float(r["rating"])
        users[r["userId"]]["signals"][doc] = STARS[value]
        users[r["userId"]]["ratings"].append((doc, value, r["timestamp"]))
        scores[doc].append(value)
    for r in rows("tags"):
        tags[r["movieId"]][r["tag"]] += 1
        users[r["userId"]]["tags"].append((r["movieId"], r["tag"], r["timestamp"]))
    items = {}
    for r in rows("movies"):
        doc, title = r["movieId"], r["title"].strip()
        genres = r["genres"].replace("(no genres listed)", "Unclassified").split("|")
        year = re.search(r"\((\d{4})\)$", title)
        decade = str(int(year[1]) // 10 * 10) + "s" if year else "Undated"
        items[doc] = item(
            title,
            genres,
            decade,
            {"Decade": decade, "MovieLens ID": doc},
            {**dict.fromkeys(genres, 3), decade: 2},
            group=doc,
            Tags=[tag for tag, _ in tags[doc].most_common(10)],
        )
        if scores[doc]:
            items[doc].update(
                rating=round(mean(scores[doc]), 2), reviews=len(scores[doc])
            )
    return observed(
        items,
        users,
        {
            "Which genres do you like?": sorted(
                {k for i in items.values() for k in i["labels"] if k != "Unclassified"}
            ),
            "Which decades?": [
                d for d, _ in Counter(i["meta"] for i in items.values()).most_common(10)
            ],
        },
        STARS,
    )
