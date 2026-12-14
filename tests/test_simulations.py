"""Local host integration checks. No live data or network required."""

import json
import sqlite3
from contextlib import closing
from io import BytesIO
from uuid import uuid4
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from simulations.app import create_app
from simulations.data import recipes, restaurants

REC = "/api/recipes"
REST = "/api/restaurants"
LOGIN = {"name": "Ava", "password": "sample"}


def places():
    # A catalog row with no cuisine must survive the join. An auxiliary row
    # without a corresponding restaurant must not become a recommendation.
    files = {
        "geoplaces2": """placeID,name,city,price,address,state,Rambience,dress_code,alcohol
1,Café Amor,s.l.p.,low,?,SLP,familiar,informal,No_Alcohol_Served
2,Cafe Sol,San Luis Potosi,high,Centro,SLP,quiet,formal,Full_Bar
3,Cafe Luna,?,low,?,SLP,familiar,casual,Wine-Beer""",
        "chefmozcuisine": "placeID,Rcuisine\n1,Mexican\n2,Italian\n99,Chinese",
        "chefmozparking": "placeID,parking_lot\n1,street",
        "chefmozhours4": "placeID,hours,days\n1,08:00-20:00;,Sun;",
        "chefmozaccepts": "placeID,Rpayment\n1,cash",
        "userprofile": "userID,budget\nu,low\nv,high",
        "usercuisine": "userID,Rcuisine\nu,Mexican",
        "userpayment": "userID,Upayment\nu,cash",
        "rating_final": """userID,placeID,rating,food_rating,service_rating
u,1,2,1,0
v,1,0,1,1
v,2,2,2,1
u,3,1,1,1""",
    }
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name + ".csv", data.encode("latin1"))
    return restaurants(buf.getvalue())


@pytest.fixture
def catalogs():
    dishes = recipes(
        [
            {
                "id": i,
                "name": f"Rice {i}",
                "cuisine": cuisine,
                "mealType": ["Dinner"],
                "ingredients": ["Rice", "Fresh basil"],
                "instructions": ["Cook"],
                "tags": ["Rice"],
                "difficulty": "Easy",
                "userId": i,
                "prepTimeMinutes": 5,
                "cookTimeMinutes": 15,
                "servings": 2,
                "caloriesPerServing": 300,
                "rating": 4.5,
                "reviewCount": 10,
            }
            for i, cuisine in enumerate(("Italian", "Japanese", "Japanese"), 1)
        ]
    )
    return {"recipes": dishes, "restaurants": places()}


@pytest.fixture
def client(tmp_path, catalogs):
    with TestClient(create_app(tmp_path, catalogs)) as http:
        yield http


def post(c, path, **fields):
    return c.post(path, json=fields).raise_for_status().json()


def start(c, app=REC, choice="Italian", name="Ava"):
    post(c, app + "/signup", **{**LOGIN, "name": name})
    post(c, app + "/preferences", choices=[choice])


def feed(c, app=REC, query="", **params):
    return post(c, app + "/feed", query=query, **params)["items"]


def test_import_and_restart(client, catalogs, tmp_path):
    places = catalogs["restaurants"]
    assert places.users["u"]["ratings"]["1"] == (2, 1, 0)
    assert places.users["u"]["cuisines"] == ["Mexican"]
    assert places.items["1"]["details"]["facts"]["Service"] == "0.5 / 2"
    assert places.items["1"]["reviews"] == 2
    assert places.items["1"]["rating"] == 1
    assert places.items["1"]["details"]["Hours"] == ["Sun 08:00-20:00"]
    assert places.matches("san LUIS potosi") == ["1", "2"]
    assert places.matches("café") == ["1", "2", "3"]
    assert places.matches("Chinese") == []
    assert catalogs["recipes"].users["author/1"]["published"] == ["1"]
    assert catalogs["recipes"].items["1"]["reviews"] == 10
    start(client)
    item = feed(client)[0]
    post(client, REC + "/event", action="open", id=item["id"], token=item["token"])
    post(
        client,
        REC + "/event",
        action="rate",
        id=item["id"],
        token=item["token"],
        value=5,
        revision=1,
    )
    post(client, REC + "/logout")
    with TestClient(create_app(tmp_path, catalogs)) as restarted:
        post(restarted, REC + "/login", **LOGIN)
        assert restarted.get(REC + "/session").json()["choices"] == ["Italian"]
        assert restarted.get(REC + "/history").json()["items"][0]["value"] == 5
    with closing(sqlite3.connect(tmp_path / "simulations.sqlite")) as db:
        assert (
            db.execute(
                "SELECT count(*) FROM events WHERE app='restaurants' AND token IS NULL"
            ).fetchone()[0]
            == 4
        )
        assert (
            db.execute(
                "SELECT count(*) FROM profiles WHERE app='restaurants'"
            ).fetchone()[0]
            == 2
        )


@pytest.mark.parametrize(
    "app,query,choice,other",
    [(REC, "basil", "Italian", "Japanese"), (REST, "cafe", "Mexican", "Italian")],
)
def test_personalized_discovery_and_search(client, app, query, choice, other):
    assert client.post(app + "/feed", json={}).status_code == 401
    post(client, app + "/signup", **LOGIN)
    assert client.post(app + "/feed", json={}).status_code == 409
    assert (
        client.post(app + "/preferences", json={"choices": ["Unknown"]}).status_code
        == 400
    )
    post(client, app + "/preferences", choices=[choice])
    assert feed(client, app)[0]["id"] == "1"
    items = feed(client, app, query)
    assert items[0]["id"] == "1"
    assert items[0]["score"] > items[1]["score"] == 0
    assert not feed(client, app, "zzz")
    assert not feed(client, app, "?!")
    post(client, app + "/logout")
    start(client, app, other, "Bob")
    second = feed(client, app, query)
    assert {i["id"] for i in second} == {i["id"] for i in items}
    assert second[0]["labels"][0] == other
    assert next(i["score"] for i in second if i["id"] == "1") == 0


@pytest.mark.parametrize("app,low,neutral,high", [(REC, 1, 3, 5), (REST, 0, 1, 2)])
def test_signed_feedback_retry_and_undo(client, tmp_path, app, low, neutral, high):
    start(client, app, "Italian" if app == REC else "Mexican")
    req = uuid4().hex
    initial = feed(client, app, request_id=req)
    item = next(i for i in initial if i["id"] == "2")
    token = item["token"]
    url = app + "/items/" + token

    def send(action, **fields):
        return post(
            client, app + "/event", id="2", token=token, action=action, **fields
        )

    def score():
        return next(
            i["score"]
            for i in feed(client, app, "rice" if app == REC else "cafe")
            if i["id"] == "2"
        )

    assert client.get(app + "/history").json()["items"] == []
    assert score() == 0
    send("$visible")
    assert score() == 0
    send("open")
    send("open")
    opened = score()
    assert opened > 0
    if app == REC:
        # Feedback from outside a search allowlist must still affect a related hit.
        hits = feed(client, app, "Rice 3")
        assert len(hits) == 1 and hits[0]["score"] > 0
    send("read")
    read = score()
    assert read > opened
    assert send("rate", value=high, revision=1) == send("rate", value=high, revision=1)
    assert score() > read
    send("rate", value=neutral, revision=2)
    assert score() == 0
    send("rate", value=low, revision=3)
    assert score() < 0
    assert "2" not in [i["id"] for i in feed(client, app)]
    assert client.get(url).json()["value"] == low
    assert client.get(url).json()["score"] == item["score"] == 0
    send("rate", value=None, revision=4)
    assert score() == read
    assert feed(client, app, request_id=req) == initial
    assert client.get(url).json()["value"] is None
    with closing(sqlite3.connect(tmp_path / "simulations.sqlite")) as db:
        events = db.execute(
            "SELECT body FROM events WHERE token=? ORDER BY rowid", (token,)
        )
        assert [json.loads(r[0])["action"] for r in events] == [
            "$visible",
            "open",
            "read",
            f"rate-{high}",
            f"rate-{neutral}",
            f"rate-{low}",
            "clear",
        ]


def test_isolation_validation_and_session(client):
    start(client)
    item = feed(client)[0]
    data = {
        "id": item["id"],
        "token": item["token"],
        "action": "rate",
        "revision": 1,
        "value": 5,
    }
    assert client.post(REC + "/event", json={**data, "id": "2"}).status_code == 409
    assert client.post(REC + "/event", json={**data, "value": 0}).status_code == 400
    assert client.post(REC + "/event", json={**data, "value": True}).status_code == 422
    assert (
        client.post(
            REC + "/event", json=data, headers={"Origin": "https://foreign.example"}
        ).status_code
        == 403
    )
    start(client, REST, "Mexican")
    assert client.post(REST + "/event", json={**data, "value": 2}).status_code == 409
    post(client, REC + "/event", **data)
    assert client.post(REC + "/event", json={**data, "value": 1}).status_code == 409
    post(client, REC + "/logout")
    assert client.get(REST + "/session").json()["name"] == "Ava"
    assert client.get(REC + "/history").status_code == 401
    assert (
        client.post(REC + "/login", json={**LOGIN, "password": "wrong!"}).status_code
        == 401
    )
    assert client.post(REC + "/signup", json=LOGIN).status_code == 409
    start(client, REC, "Japanese", "Bob")
    assert client.get(REC + "/items/" + item["token"]).status_code == 404
    assert client.post(REC + "/event", json=data).status_code == 409
    assert client.get(REC + "/history").json()["items"] == []
    assert client.get("/simulations.sqlite").status_code == 404
    assert client.get("/").is_success


def test_activity_rating_is_organic_and_checks_ownership(client, tmp_path):
    start(client)
    item = feed(client)[0]
    url = REC + "/event"
    ref = {"token": item["token"], "id": item["id"]}
    change = dict(**ref, action="rate", revision=1, value=1, from_history=True)
    assert client.post(url, json=change).status_code == 404
    post(client, url, **ref, action="open")
    assert post(client, url, **change)["value"] == 1
    assert post(client, url, **change)["revision"] == 1
    with closing(sqlite3.connect(tmp_path / "simulations.sqlite")) as db:
        assert db.execute(
            "SELECT token FROM events WHERE event_id LIKE 'activity/%'"
        ).fetchall() == [(None,)]
