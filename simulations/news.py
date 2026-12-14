"""Optional, local-only EB-NeRD demo. Requires the user's licensed files."""

from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path

from .catalogs import choices, item
from .history import observed


def news(root: Path):
    try:
        parquet = import_module("pyarrow.parquet")
    except ModuleNotFoundError:
        raise SystemExit(
            "Use uv run --locked --with pyarrow python -m simulations --ebnerd DIR"
        ) from None

    def rows(name, columns):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Expected extracted EB-NeRD file {path}")
        with parquet.ParquetFile(path) as reader:
            for batch in reader.iter_batches(columns=columns):
                yield from batch.to_pylist()

    behaviors = rows(
        "train/behaviors.parquet",
        ["user_id", "impression_id", "article_ids_inview", "article_ids_clicked"],
    )
    history = rows(
        "train/history.parquet",
        ["user_id", "article_id_fixed", "read_time_fixed", "scroll_percentage_fixed"],
    )
    articles = rows(
        "articles.parquet",
        [
            "article_id",
            "title",
            "subtitle",
            "body",
            "published_time",
            "category_str",
            "topics",
        ],
    )
    return from_records(behaviors, history, articles)


def from_records(behaviors, history, articles):
    users: dict = defaultdict(
        lambda: {"signals": Counter(), "impressions": [], "history": []}
    )
    views, clicks = Counter(), Counter()
    for r in behaviors:
        shown, clicked = r["article_ids_inview"] or [], r["article_ids_clicked"] or []
        user = users[r["user_id"]]
        user["impressions"].append((r["impression_id"], shown, clicked))
        views.update(shown)
        clicks.update(clicked)
        user["signals"].update(map(str, clicked))
    for r in history:
        user = users[r["user_id"]]
        ids = r["article_id_fixed"] or []
        user["history"].append(
            (ids, r.get("read_time_fixed"), r.get("scroll_percentage_fixed"))
        )
        user["signals"].update(map(str, ids))

    items = {}
    selected = {k for k, _ in clicks.most_common(350)}
    for r in articles:
        key = r["article_id"]
        if key not in selected or not r["title"]:
            continue
        category = r["category_str"] or "Other"
        date = str(r["published_time"])[:10]
        topics = r.get("topics") or []
        items[str(key)] = item(
            r["title"],
            [category],
            date,
            {
                "Published": date,
                "Language": "Danish",
                "Listed in view": views[key],
                "Clicks": clicks[key],
            },
            {**dict.fromkeys(topics, 1.5), category: 3},
            subtitle=r["subtitle"] or "",
            group=str(key),
            Article=[r["body"]] if r["body"] else [],
            Topics=topics,
        )
    if not items:
        raise ValueError("No clicked article IDs match articles.parquet.")
    return observed(
        items, users, {"Which sections do you read?": choices(items, limit=25)}
    )
