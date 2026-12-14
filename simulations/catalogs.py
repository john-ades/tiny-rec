"""Curated catalogs without individual ratings. No source users are invented."""

import csv
import re
from collections import Counter, defaultdict
from html import unescape
from pathlib import PurePosixPath
from zipfile import ZipFile

from .data import Dataset, words

BINARY: dict[float, float] = {0: -1, 1: 1}


def item(name, labels, meta, facts, features, *, subtitle="", group="", **sections):
    """Only display fields leave the host. Search spans labels, facts and details."""
    parts = [name, *labels, meta, subtitle, *facts.values()]
    for values in sections.values():
        parts.extend(values)
    return {
        "name": name,
        "labels": labels,
        "meta": meta,
        "subtitle": subtitle,
        "features": features,
        "group": group,
        "search": " ".join(words(" ".join(map(str, parts)))),
        "details": {"facts": facts, **sections},
    }


def choices(items, key=0, limit=16):
    counts = Counter(i["labels"][key] for i in items.values() if len(i["labels"]) > key)
    return [name for name, _ in counts.most_common(limit)]


def samples(items, questions, *, document_revision=1):
    """One explicitly fictional enthusiast per option, disjoint from real accounts."""
    users, ratings = {}, []
    for question, values in questions.items():
        questions[question] = []
        for topic in values:
            docs = [doc for doc, row in items.items() if topic in row["features"]]
            if not docs:
                continue
            questions[question].append(topic)
            user = "synthetic/" + topic
            users[user] = {"likes": topic, "examples": docs}
            ratings.extend((user, doc, 1) for doc in docs)
    return Dataset(
        items, users, ratings, questions, BINARY, document_revision=document_revision
    )


def cars(lines):
    items = {}
    for index, line in enumerate(lines, 1):
        mpg, cylinders, displacement, power, mass, acceleration, year, origin, model = (
            line.split(maxsplit=8)
        )
        region = {"1": "United States", "2": "Europe", "3": "Japan"}[origin]
        name = model.strip(' "\n').title()
        year = 1900 + int(year)
        fuel = (
            "30+ MPG"
            if float(mpg) >= 30
            else "20–29 MPG"
            if float(mpg) >= 20
            else "Under 20 MPG"
        )
        engine = cylinders + " cylinders"
        weight = (
            "Lightweight"
            if float(mass) < 2500
            else "Midweight"
            if float(mass) < 3500
            else "Heavyweight"
        )
        era = (
            "1970–1974" if year < 1975 else "1975–1979" if year < 1980 else "1980–1982"
        )
        features = {
            region: 2,
            fuel: 2.5,
            engine: 2,
            weight: 2,
            era: 2,
            "make/" + name.split()[0]: 1.4,
        }
        # Overlapping bins keep similar measurements close. Cap their joint
        # norm at one so every selected category clears the interest threshold.
        for key, value, width in (
            ("mpg", mpg, 8),
            ("hp", power, 40),
            ("lb", mass, 600),
            ("year", year, 4),
        ):
            if value != "?":
                x = float(value) / width
                features[f"{key}/{int(x)}"] = 0.5 * (1 - (x % 1))
                features[f"{key}/{int(x) + 1}"] = 0.5 * (x % 1)
        facts = {
            "Year": year,
            "Horsepower": "Unknown" if power == "?" else f"{float(power):g} hp",
            "Weight": f"{float(mass):,.0f} lb",
            "Displacement": f"{float(displacement):g} in³",
            "Acceleration": f"{float(acceleration):g} s",
        }
        items[str(index)] = item(
            f"{year} {name}",
            [region, engine],
            f"{float(mpg):g} MPG",
            facts,
            features,
            subtitle=engine,
            group=name,
            Profile=[fuel, weight, era],
        )
    return samples(
        items,
        {
            "Where are your favorite cars from?": choices(items),
            "What mileage fits your plans?": ["30+ MPG", "20–29 MPG", "Under 20 MPG"],
            "Which specs catch your eye?": choices(items, 1)
            + ["Lightweight", "Midweight", "Heavyweight"],
            "Which model years?": ["1970–1974", "1975–1979", "1980–1982"],
        },
        document_revision=2,
    )


def boutique(products):
    items = {}
    for p in products:
        price = int(p["priceUsd"]["units"]) + p["priceUsd"]["nanos"] / 1e9
        budget = "Under $25" if price < 25 else "$25–$75" if price <= 75 else "Over $75"
        categories = [c.title() for c in p["categories"]]
        items[p["id"]] = item(
            p["name"],
            categories,
            f"${price:.2f}",
            {"Budget": budget, "Product ID": p["id"]},
            {**dict.fromkeys(categories, 3), budget: 2},
            Description=[p["description"]],
        )
        items[p["id"]]["photo"] = "boutique-" + p["id"] + ".jpg"
    return samples(
        items,
        {
            "What are you shopping for?": sorted(
                {c for i in items.values() for c in i["labels"]}
            ),
            "Which prices suit you?": sorted(
                {i["details"]["facts"]["Budget"] for i in items.values()}
            ),
        },
    )


def plain(text):
    return " ".join(unescape(re.sub("<[^>]+>", " ", text or "")).split())


def gallery(rows):
    items = {}
    for r in rows:
        if r["share_license_status"] != "CC0" or not (r.get("images") or {}).get("web"):
            continue
        kind = r["type"]
        if kind not in {
            "Painting",
            "Drawing",
            "Ceramic",
            "Print",
            "Metalwork",
            "Silver",
            "Textile",
            "Glass",
            "Jewelry",
            "Furniture and woodwork",
        }:
            continue
        period = r.get("creation_date_earliest")
        era = (
            "Undated"
            if period is None
            else "Before 1500"
            if period < 1500
            else "1500–1799"
            if period < 1800
            else "1800–1899"
            if period < 1900
            else "From 1900"
        )
        artists = [
            a["description"] for a in r.get("creators") or [] if a.get("description")
        ]
        artist = artists[0].split(" (")[0] if artists else "Unknown artist"
        culture = ", ".join(r.get("culture") or []) or "Unspecified"
        dept = r.get("department") or "Other"
        doc = str(r["id"])
        features = {kind: 3, era: 2, dept: 2, "culture/" + culture: 1.2}
        if artists:
            features["artist/" + artist] = 2
        facts = {
            "Date": r.get("creation_date") or era,
            "Culture": culture,
            "Technique": plain(r.get("technique")) or "Unknown",
            "Accession": r["accession_number"],
        }
        items[doc] = item(
            plain(r["title"]),
            [kind, era],
            facts["Date"],
            facts,
            features,
            subtitle=artist,
            group=artist if artists else doc,
            Collection=[dept, *artists],
            About=list(
                filter(
                    None, [plain(r.get("description")), plain(r.get("did_you_know"))]
                )
            ),
            Credit=[plain(r.get("creditline")) or "Cleveland Museum of Art"],
        )
        items[doc]["photo"] = f"art-{doc}.jpg"
        if len(items) == 250:
            break
    return samples(
        items,
        {
            "What would you like to see?": choices(items),
            "Which periods interest you?": choices(items, 1),
        },
    )


# Use development and productivity families only. Examples are rendered as text.
GUIDES = {
    "Version control": "git jj hg",
    "Python": "python pip uv poetry conda pytest ruff",
    "JavaScript": "node npm pnpm yarn bun deno",
    "Containers": "docker podman",
    "Rust & Go": "cargo rustup go rustc",
    "Media": "ffmpeg magick convert identify ffprobe sox pandoc",
    "Text & data": "awk grep sort uniq jq yq xml sed cut wc diff head tail cat",
    "Editors": "vim nvim nano emacs code helix micro",
    "Packages": "brew apt dnf pacman flatpak snap winget choco scoop",
    "Desktop": "open pbcopy pbpaste defaults say caffeinate textutil sw_vers xdg gsettings notify-send where clip notepad winver explorer",
}


def guides(archive: ZipFile):
    platforms = {
        "common": "Cross-platform",
        "linux": "Linux",
        "osx": "macOS",
        "windows": "Windows",
    }
    items, counts = {}, Counter()
    preferred = {
        "git-log",
        "git-status",
        "git-diff",
        "git-show",
        "git-blame",
        "git-switch",
        "git-restore",
        "git-branch",
        "git-commit",
        "git-add",
        "pip",
        "npm",
        "uv",
        "docker",
        "go",
        "cargo",
        "brew",
        "python",
        "podman",
        "conda",
        "uv-run",
        "pip-install",
        "npm-install",
        "npm-run",
        "docker-run",
        "docker-compose",
    }
    for path in sorted(
        archive.namelist(), key=lambda p: (PurePosixPath(p).stem not in preferred, p)
    ):
        parts = PurePosixPath(path).parts
        if (
            len(parts) != 4
            or parts[1] != "pages"
            or parts[2] not in platforms
            or not path.endswith(".md")
        ):
            continue
        platform = platforms[parts[2]]
        command = parts[3][:-3]
        family = command.split("-")[0]
        category = next(
            (t for t, names in GUIDES.items() if family in names.split()), None
        )
        if not category or counts[category] >= 42:
            continue
        lines = archive.read(path).decode().splitlines()
        description = [
            s[2:] for s in lines if s.startswith("> ") and "More information:" not in s
        ]
        examples = [
            f"{lines[i - 2][2:]}\n{line.strip('`')}"
            for i, line in enumerate(lines)
            if i >= 2 and line.startswith("`") and lines[i - 2].startswith("- ")
        ]
        if not description or not examples:
            continue
        counts[category] += 1
        doc = f"{parts[2]}-{command}"
        items[doc] = item(
            lines[0].removeprefix("# "),
            [category, platform],
            platform,
            {"Platform": platform, "Language": "English", "Family": family},
            {category: 3, platform: 2, "tool/" + family: 2},
            subtitle=description[0],
            group=family,
            Notes=description[1:],
            Examples=examples,
        )
    data = samples(
        items,
        {
            "What do you work with?": choices(items),
            "Where do you work?": choices(items, 1),
        },
    )
    # A complete subcommand should open its own guide rather than match every
    # reference to it in other commands' examples.
    data.exact_titles = True
    return data


def careers(archive: ZipFile):
    def rows(name):
        data = archive.read("db_29_3_text/" + name + ".txt").decode("utf-8-sig")
        return csv.reader(data.splitlines(), delimiter="\t")

    groups = {
        "11": "Management",
        "13": "Business & finance",
        "15": "Computing",
        "17": "Engineering",
        "19": "Science",
        "21": "Community services",
        "23": "Law",
        "25": "Education",
        "27": "Arts & media",
        "29": "Healthcare",
        "31": "Healthcare support",
        "35": "Food service",
        "37": "Grounds & buildings",
        "39": "Personal care",
        "41": "Sales",
        "43": "Administration",
        "45": "Agriculture",
        "47": "Construction",
        "49": "Repair",
        "53": "Transportation",
    }
    roles = defaultdict(list)
    tasks = defaultdict(list)
    for code, _, task, kind, *_ in rows("Task Statements"):
        if kind == "Core":
            tasks[code].append(task)
    for code, title, summary in rows("Occupation Data"):
        if code[:2] in groups and tasks.get(code):
            roles[code[:2]].append((code, title, summary))
    items = {}
    for prefix, group in groups.items():
        options = sorted(
            roles[prefix],
            key=lambda r: (
                r[1]
                not in {
                    "Software Developers",
                    "Data Scientists",
                    "Graphic Designers",
                    "Electricians",
                    "Registered Nurses",
                    "Accountants and Auditors",
                    "Elementary School Teachers, Except Special Education",
                    "Chefs and Head Cooks",
                },
                r[0],
            ),
        )
        # Sample across the occupational group, not just the first titles.
        size = min(5, len(options))
        for j in range(size):
            code, title, summary = options[j * len(options) // size]
            items[code] = item(
                title,
                [group],
                code,
                {"Group": group, "O*NET-SOC": code},
                {group: 3},
                subtitle=summary.split(". ")[0].rstrip(".") + ".",
                Overview=[summary],
                Tasks=tasks[code][:5],
            )
    for section in ("Skills", "Knowledge", "Work Activities"):
        ranks = defaultdict(list)
        for code, _, name, scale, value, *_ in rows(section):
            if code in items and scale == "IM":
                ranks[code].append((float(value), name))
        for code, row in items.items():
            top = sorted(ranks[code], reverse=True)[:5]
            row["details"][section] = [name for _, name in top]
            # A field such as Science can also appear in the skills data.
            for score, name in top:
                row["features"][name] = max(row["features"].get(name, 0), score / 4)
            row["search"] += " " + " ".join(words(" ".join(row["details"][section])))
    skills = Counter(s for i in items.values() for s in i["details"]["Skills"])
    return samples(
        items,
        {
            "Which fields interest you?": list(groups.values()),
            "Which skills do you enjoy using?": [s for s, _ in skills.most_common(10)],
        },
        document_revision=2,
    )
