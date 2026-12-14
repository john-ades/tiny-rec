"""Extra host adapters must work without any external services during tests."""

import sqlite3
from contextlib import closing, contextmanager
from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from simulations import catalogs, history, news
from simulations.app import create_app


@contextmanager
def archive(files):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as out:
        for path, contents in files.items():
            out.writestr(path, contents)
    with ZipFile(buffer) as z:
        yield z


def test_auto_missing_hp():
    source = catalogs.cars(['32 4 98 ? 2100 15 82 3 "toyota example"'])
    car = next(iter(source.items.values()))
    assert car["details"]["facts"]["Horsepower"] == "Unknown"
    assert source.matches("toyota 1982")
    assert source.ratings
    assert all(u.startswith("synthetic/") for u in source.users)


def test_coarse_car_preferences_survive_numeric_interpolation():
    from math import hypot

    data = catalogs.cars(['21 6 140 95 3100 12 76 2 "example one"'])
    features = data.items["1"]["features"]
    for options in data.questions.values():
        for topic in options:
            assert features[topic] / hypot(*features.values()) >= 0.38


def test_reference_pages_keep_text_and_skip_translations():
    page = "# git log\n\n> Project history.\n\n- Show one entry:\n\n`git log -1`"
    with archive(
        {
            "tldr-v/pages/common/git-log.md": page,
            "tldr-v/pages/common/git-show.md": page.replace(
                "# git log", "# git show"
            ).replace("Project", "Revision"),
            "tldr-v/pages.fr/common/git-log.md": page,
            "tldr-v/pages/common/unknown.md": page,
        }
    ) as z:
        data = catalogs.guides(z)
    assert data.matches("project log") == ["common-git-log"]
    assert data.matches("git log") == ["common-git-log"]
    assert len(data.matches("git")) == 2
    assert data.items["common-git-log"]["details"]["Examples"] == [
        "Show one entry:\ngit log -1"
    ]


def test_gallery_filters_and_cleans_text(tmp_path):
    row = {
        "id": 1,
        "type": "Painting",
        "share_license_status": "CC0",
        "images": {"web": {"url": "https://example.org"}},
        "title": "A &amp; B",
        "creation_date_earliest": 1798,
        "accession_number": "ABC",
        "description": "<p>Water</p>",
    }
    data = catalogs.gallery(
        [
            row,
            dict(row, id=2, images=None),
            dict(row, id=3, share_license_status="restricted"),
        ]
    )
    assert list(data.items) == ["1"]
    assert data.items["1"]["name"] == "A & B"
    assert data.items["1"]["details"]["About"] == ["Water"]
    with TestClient(create_app(tmp_path, {"art": data})) as http:
        assert http.get("/photos/art-2.jpg").status_code == 404
        assert http.get("/photos/art-1.jpg").status_code == 404


def test_boutique_categories_and_cents():
    shop = catalogs.boutique(
        [
            {
                "id": "one",
                "name": "Mug",
                "categories": ["kitchen", "gifts"],
                "priceUsd": {"units": "24", "nanos": 990000000},
                "description": "Tea",
            }
        ]
    )
    assert shop.matches("gifts tea") == ["one"]
    assert shop.items["one"]["meta"] == "$24.99"
    assert "Under $25" in shop.items["one"]["features"]


def test_careers_matches_tasks_and_important_skills():
    files = {
        "Occupation Data": "15-1\tDeveloper\tWrites software.\n15-2\tOther\tNo tasks.",
        "Task Statements": "15-1\t0\tMaintain code\tCore\n15-1\t1\tOther work\tSupplemental",
        "Skills": "15-1\t0\tProgramming\tIM\t4\n15-1\t0\tWriting\tLV\t5",
        "Knowledge": "15-1\t0\tComputing\tIM\t3",
        "Work Activities": "",
    }
    with archive({"db_29_3_text/" + k + ".txt": v for k, v in files.items()}) as z:
        data = catalogs.careers(z)
    assert list(data.items) == ["15-1"]
    assert data.matches("code programming computing") == ["15-1"]
    assert data.items["15-1"]["details"]["Skills"] == ["Programming"]
    assert data.items["15-1"]["features"]["Computing"] == 3
    assert not data.matches("supplemental")


def test_chinook_uses_invoice_lines_and_playlists(tmp_path):
    path = tmp_path / "chinook.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE Track (TrackId,Name,AlbumId,GenreId,Composer,Milliseconds,UnitPrice);
        CREATE TABLE PlaylistTrack (TrackId, PlaylistId);
        CREATE TABLE Playlist (PlaylistId, Name);
        CREATE TABLE Artist (ArtistId,Name);
        CREATE TABLE Album (AlbumId,ArtistId,Title);
        CREATE TABLE Genre (GenreId,Name);
        CREATE TABLE Invoice (InvoiceId,CustomerId,InvoiceDate);
        CREATE TABLE InvoiceLine (InvoiceId,TrackId,Quantity);
        INSERT INTO Track VALUES (1,'Tango',2,3,NULL,183000,0.99);
        INSERT INTO Artist VALUES (4,'DJ');
        INSERT INTO Album VALUES (2,4,'Dance');
        INSERT INTO Genre VALUES (3,'Jazz');
        INSERT INTO Playlist VALUES (5,'Late night');
        INSERT INTO PlaylistTrack VALUES (1,5);
        INSERT INTO Invoice VALUES (6,7,'2008-03-01');
        INSERT INTO InvoiceLine VALUES (6,1,2);
        """)
    music = history.music(path)
    assert music.matches("jazz night dance DJ") == ["1"]
    assert music.users[7]["purchases"] == [(6, "2008-03-01", "1", 2)]
    assert music.items["1"]["meta"] == "3:03"
    assert not music.ratings


def test_web_visitors_from_different_splits_are_distinct():
    pages = 'A,1,1,"Office","/office"\nA,2,1,"FAQ","/faq"\nC,8,8\nV,1,1\n'
    with archive(
        {"anonymous-msweb.data": pages + "V,2,1\n", "anonymous-msweb.test": pages}
    ) as z:
        data = history.web(z)
    assert len(data.users) == 2
    assert data.items["1"]["details"]["facts"]["Visitors"] == 2
    assert data.items["2"]["details"]["Often visited together"] == ["Office"]
    assert any(k.startswith("audience/") for k in data.items["2"]["features"])
    assert not data.ratings


def test_retail_records_returns_without_creating_ratings():
    rows = [
        ("1", "12345", "RED TOTE", "3", "42", "1.5", "buyer"),
        ("C2", "12345", "RED TOTE", "-2", "43", "1.5", "buyer"),
        ("3", "POST", "POSTAGE", "1", "44", "2.5", "other"),
    ]
    data = history.retail(rows)
    assert list(data.items) == ["12345"]
    assert data.items["12345"]["details"]["facts"]["Net units"] == 1
    assert data.users["buyer"]["signals"]["12345"] == 1
    assert len(data.users["buyer"]["orders"]) == 2
    assert not data.ratings


def test_news_uses_clicks_and_history_without_inferring_interest_from_exposure():
    behaviors = [
        {
            "user_id": 1,
            "impression_id": 8,
            "article_ids_inview": [5, 6, 7],
            "article_ids_clicked": [5],
        },
        {
            "user_id": 2,
            "impression_id": 9,
            "article_ids_inview": [6],
            "article_ids_clicked": [6],
        },
    ]
    past = [
        {
            "user_id": 1,
            "article_id_fixed": [6],
            "read_time_fixed": [20],
            "scroll_percentage_fixed": [85],
        }
    ]
    articles = [
        {
            "article_id": i,
            "title": "Bøger",
            "subtitle": "Dansk",
            "body": "Læse",
            "category_str": "Kultur",
            "published_time": "2019-01-02",
            "topics": ["Kultur"],
        }
        for i in [5, 6, 7]
    ]
    data = news.from_records(behaviors, past, articles)
    assert data.matches("bøger læse") == ["5", "6"]
    assert data.items["6"]["details"]["facts"]["Listed in view"] == 2
    assert data.users[1]["signals"] == {"5": 1, "6": 1}
    assert data.users[1]["history"] == [([6], [20], [85])]
    assert data.users[1]["impressions"] == [(8, [5, 6, 7], [5])]
    assert not data.ratings
    with pytest.raises(ValueError, match="No clicked"):
        news.from_records([], past, articles)


def movie_sample():
    files = {
        "movies": "movieId,title,genres\n1,Sun (1991),Comedy|Drama\n2,Moon (1986),Fantasy",
        "ratings": "userId,movieId,rating,timestamp\n5,1,4.5,15\n6,1,0.5,16",
        "tags": "userId,movieId,tag,timestamp\n5,1,bright,32",
    }
    with archive({"ml-latest-small/" + k + ".csv": v for k, v in files.items()}) as z:
        return history.movies(z)


def test_movies_tags_ratings_and_decades():
    data = movie_sample()
    assert data.matches("bright drama 1990s") == ["1"]
    assert data.items["1"]["rating"] == 2.5
    assert data.users["5"]["tags"] == [("1", "bright", "32")]
    assert data.users["6"]["signals"]["1"] < 0
    assert "rating" not in data.items["2"]


@pytest.mark.parametrize(
    "app,topic,other,high,low",
    [("cars", "Europe", "Japan", 1, 0), ("movies", "Comedy", "Fantasy", 4.5, 0.5)],
)
def test_new_rating_scales_and_personal_search(tmp_path, app, topic, other, high, low):
    data = (
        movie_sample()
        if app == "movies"
        else catalogs.cars(
            [
                '21 6 140 95 3100 12 76 2 "example one"',
                '32 4 98 ? 2100 15 82 3 "example two"',
            ]
        )
    )
    base = f"/api/{app}/"
    with TestClient(create_app(tmp_path, {app: data})) as http:

        def submit(path, **body):
            return http.post(base + path, json=body).raise_for_status().json()

        def results():
            return submit("feed", query="19")["items"]

        assert http.get("/api/catalogs").json() == {app: 2}
        submit("signup", name="Pat", password="secret")
        submit("preferences", choices=[other])
        assert results()[0]["id"] == "2"
        submit("preferences", choices=[topic])
        first, second = results()
        assert first["id"] == "1" and first["score"] > second["score"] == 0
        event = {"id": "2", "token": second["token"]}
        submit("event", action="open", **event)
        opened = next(i["score"] for i in results() if i["id"] == "2")
        assert opened > 0
        rate = dict(event, action="rate", revision=1)
        for invalid in [0.25, True, "1", 6]:
            assert http.post(
                base + "event", json=dict(rate, value=invalid)
            ).status_code in (400, 422)
        assert submit("event", value=high, **rate) == submit(
            "event", value=high, **rate
        )
        assert http.get(base + "history").json()["items"][0]["value"] == high
        assert next(i["score"] for i in results() if i["id"] == "2") > opened
        submit("event", action="rate", value=low, revision=2, **event)
        assert [i["id"] for i in submit("feed")["items"]] == ["1"]
        assert http.get(base + "items/" + second["token"]).json()["score"] == 0
        submit("event", action="rate", value=None, revision=3, **event)
        assert next(i["score"] for i in results() if i["id"] == "2") == opened


@pytest.mark.parametrize("size, shown", [(130, 130), (398, 48)])
def test_broad_search_shows_total_and_limits_large_collections(tmp_path, size, shown):
    data = catalogs.cars(
        [f'32 4 98 ? 2100 15 82 3 "toyota type {i}"' for i in range(size)]
    )
    with TestClient(create_app(tmp_path, {"cars": data})) as http:

        def post(path, **body):
            return http.post("/api/cars/" + path, json=body).raise_for_status().json()

        post("signup", name="Lee", password="sample")
        post("preferences", choices=["Japan"])
        result = post("feed", query="toyota")
        assert result["total"] == size
        assert len({row["id"] for row in result["items"]}) == shown
        assert len(post("feed")["items"]) == 12
        assert not post("feed", query="missing")["items"]
