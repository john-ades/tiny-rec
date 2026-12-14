"""Private source snapshots. Never serve the raw directory as browser assets."""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

from . import catalogs, history
from .data import download

# The museum has a live API. Freeze its first response alongside the database.
SOURCES = {
    "cars": (
        "https://archive.ics.uci.edu/static/public/9/auto+mpg.zip",
        "5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003",
    ),
    "web": (
        "https://archive.ics.uci.edu/static/public/4/anonymous+microsoft+web+data.zip",
        "e91b27d314c2e553cd1600af0a370d41c88f855fbb4fef46eac162298d798fb8",
    ),
    "retail": (
        "https://archive.ics.uci.edu/static/public/352/online+retail.zip",
        "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b",
    ),
    "music": (
        "https://raw.githubusercontent.com/lerocha/chinook-database/v1.4.5/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite",
        "bdf635be69850bd3be09c9a2dbeef7ddfb80036bd3ef3381383cd03b61e4a61a",
    ),
    "boutique": (
        "https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/v0.10.3/src/productcatalogservice/products.json",
        "766cd816fb1721ec0ce8d9261214fb5e10f6b89ce70600e2d20f149c7b5afffa",
    ),
    "careers": (
        "https://www.onetcenter.org/dl_files/database/db_29_3_text.zip",
        "457a5e33555151648c421bb998743c1bd73f5a6b4d2feac677fa38d38af62c73",
    ),
    "movies": (
        "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
        "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436",
    ),
    "art": (
        "https://openaccess-api.clevelandart.org/api/artworks/?cc0=1&has_image=1&limit=500",
        "",
    ),
    "tldr": (
        "https://codeload.github.com/tldr-pages/tldr/zip/b8ab61eca6f4074e771090f6878c5dd20fa29272",
        "103524e429ea35672c3ca757434ecec6f4e108e66334ba97e55203739f550faa",
    ),
}


def snapshots(root, movies):
    folder = root / "catalogs"
    folder.mkdir(exist_ok=True)

    def fetch(name):
        path = folder / name
        url, checksum = SOURCES[name]
        if not path.exists():
            print(f"Fetching {name}…", flush=True)
        download(path, url, checksum)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, [n for n in SOURCES if movies or n != "movies"]))
    return folder


def visual_catalogs(folder: Path, photos: Path):
    rows = json.loads((folder / "art").read_bytes())["data"]
    products = json.loads((folder / "boutique").read_bytes())["products"]
    gallery = catalogs.gallery(rows)
    shop = catalogs.boutique(products)
    images = {}
    for row in rows:
        doc = str(row["id"])
        if doc in gallery.items:
            url = row["images"]["web"]["url"]
            if url.startswith("https://openaccess-cdn.clevelandart.org/"):
                gallery.photo_urls[doc] = url
    for row in products:
        images[shop.items[row["id"]]["photo"]] = (
            "https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/v0.10.3/src/frontend"
            + row["picture"]
        )

    def fetch(name):
        try:
            download(photos / name, images[name], timeout=12)
        except OSError:
            print(f"Using illustration for {name}", flush=True)

    missing = [n for n in images if not (photos / n).exists()]
    if missing:
        print(f"Caching {len(missing)} images…", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(fetch, missing))
    return {"art": gallery, "boutique": shop}


def extras(root, movielens, ebnerd):
    folder = snapshots(root, movielens)
    result = {}
    with ZipFile(folder / "tldr") as archive:
        result["guides"] = catalogs.guides(archive)
    result["music"] = history.music(folder / "music")
    with ZipFile(folder / "cars") as archive:
        result["cars"] = catalogs.cars(
            archive.read("auto-mpg.data").decode().splitlines()
        )
    result.update(visual_catalogs(folder, root / "photos"))
    with ZipFile(folder / "careers") as archive:
        result["careers"] = catalogs.careers(archive)
    with ZipFile(folder / "web") as archive:
        result["web"] = history.web(archive)
    with ZipFile(folder / "retail") as archive:
        result["retail"] = history.retail(islice(history.transactions(archive), 25000))
    if movielens:
        with ZipFile(folder / "movies") as archive:
            result["movies"] = history.movies(archive)
    if ebnerd:
        from .news import news

        result["news"] = news(ebnerd)
    return result
