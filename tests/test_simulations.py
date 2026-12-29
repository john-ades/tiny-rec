"""Local host integration checks. No live data or network required."""

import json
import sqlite3
import time
from contextlib import closing
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from simulations import recommender, training
from simulations.app import Event, create_app
from simulations.data import recipes, restaurants
from tiny_rec import bandit, engine, store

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


def test_graph_bridge_via_attribution_on_feed_and_item_page(client):
    start(client)
    before = feed(client)
    assert all("via" not in card for card in before)
    seed = next(card for card in before if card["name"] == "Rice 2")
    ref = {"id": seed["id"], "token": seed["token"]}

    def rice_three(query=""):
        return next(
            card for card in feed(client, query=query) if card["name"] == "Rice 3"
        )

    def detail(card):
        return client.get(REC + "/items/" + card["token"]).raise_for_status().json()

    post(client, REC + "/event", **ref, action="rate", revision=1, value=5)
    linked = rice_three()
    assert linked["score"] > 0
    assert linked["via"] == detail(linked)["via"] == "#rice"
    assert rice_three("Rice 3")["via"] == "#rice"
    post(client, REC + "/event", **ref, action="rate", revision=2, value=None)
    cleared = rice_three()
    assert (
        cleared["score"] == 0 and "via" not in cleared and "via" not in detail(cleared)
    )
    assert detail(linked)["via"] == "#rice"  # Pinned to its original decision.
    post(client, REC + "/event", **ref, action="open")
    assert rice_three()["via"] == "#rice"
    assert all(
        "via" not in item for item in client.get(REC + "/history").json()["items"]
    )
    post(client, REC + "/event", **ref, action="rate", revision=3, value=1)
    assert "via" not in rice_three()


def test_simulation_graph_excludes_audience_and_deduplicates_tags(catalogs):
    recipes = catalogs["recipes"]
    assert recipes.bridge_labels["author:1"] == "Chef 1"
    assert recipes.bridge_labels["tag:rice"] == "#rice"
    assert recipes.bridge_labels["1"] == "Rice 1"
    assert [e["target_id"] for e in recipes.doc_edges["1"]] == [
        "author:1",
        "genre:Italian",
        "tag:rice",
    ]
    restaurants = catalogs["restaurants"]
    assert restaurants.bridge_labels["city:San Luis Potosí"] == "San Luis Potosí"
    assert all(e["relation"] in {"city", "genre"} for e in restaurants.graph_edges)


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


def test_learning_after_display_and_positive_rating(client, tmp_path):
    start(client)
    item = feed(client)[0]
    ref = {"token": item["token"], "id": item["id"]}
    post(client, REC + "/event", **ref, action="$visible")
    post(client, REC + "/event", **ref, action="rate", value=4, revision=1)
    feed(client)
    with closing(store.connect(tmp_path / "simulations.sqlite")) as db:
        policy = engine.get_policy(db, "recipes", "discover")
        assert policy["objective"] == {
            "action": "positive",
            "window_seconds": 300,
            "positive_weight_only": True,
        }
        row = db.execute(
            "SELECT audit FROM decisions ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        assert set(json.loads(row[0])["retrieval"]["scored"]) == {
            "content-v1",
            "audience-v1",
            "relations-v1",
        }
        assert bandit.versions(db, "recipes", "discover", 2)["active"] == 0


def advance(monitor, monkeypatch, *, gap=False):
    # Advance only the local monitor. The web app has already committed all events.
    now = time.time()
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr(training, "time", clock)
    if gap:
        now += 90
    for _ in range(22):
        now += training.INTERVAL
        monitor.tick()
    return now


def test_only_first_eligible_candidate_is_trained_and_never_activated(
    client, tmp_path, monkeypatch
):
    path = tmp_path / "simulations.sqlite"
    monitor = training.Monitor(path, ["recipes", "restaurants"])
    for i in range(10):
        start(client, name=f"reader{i}")
        selected = feed(client)[0]
        ref = {"id": selected["id"], "token": selected["token"]}
        post(client, REC + "/event", **ref, action="$visible")
        post(client, REC + "/event", **ref, action="rate", value=5, revision=1)
        other = next(c for c in feed(client) if c["id"] != selected["id"])
        post(
            client,
            REC + "/event",
            id=other["id"],
            token=other["token"],
            action="$visible",
        )
        if i < 9:
            post(client, REC + "/logout")
    summary = client.get(REC + "/history").json()["learning"]
    assert summary["pending"] == 2 and not summary["trained"]
    advance(monitor, monkeypatch)
    assert client.get(REC + "/history").json()["learning"] == {
        "displayed": 2,
        "pending": 0,
        "labeled": 2,
        "positive": 1,
        "trained": True,
        "active": 0,
    }
    scope = "recipes", "discover", 2
    with closing(store.connect(path)) as db, db:
        result = bandit.versions(db, *scope)
        assert result["active"] == 0 and len(result["versions"]) == 1
        candidate = result["versions"][0]
        # The first ten displays use only onboarding choices. Each account's
        # second display has an active item, enabling audience and graph.
        assert candidate["signals"]["spaces"] == {
            "content-v1": 20,
            "audience-v1": 10,
            "relations-v1": 10,
        }
        assert candidate["retained"]["actions"] == 10
        assert not bandit.versions(db, "restaurants", "discover", 2)["versions"]
        bandit.promote(db, *scope, 1)
    feed(client)
    with closing(store.connect(path)) as db, db:
        audit = json.loads(
            db.execute(
                "SELECT audit FROM decisions ORDER BY rowid DESC LIMIT 1"
            ).fetchone()[0]
        )
        assert audit["signal_model"] == "signals-v1"
        assert bandit.rollback(db, *scope) == 0


@pytest.mark.parametrize(
    "value,edit,expected",
    [(4, None, 1), (1, None, 0), (3, None, 0), (5, 1, 0), (1, 5, None)],
)
def test_learning_follows_retained_positive_and_organic_edits(
    client, tmp_path, monkeypatch, value, edit, expected
):
    path = tmp_path / "simulations.sqlite"
    monitor = training.Monitor(path, ["recipes"])
    start(client)
    item = feed(client)[0]
    ref = {"id": item["id"], "token": item["token"]}
    for action in ("$visible", "$visible", "open"):
        post(client, REC + "/event", **ref, action=action)
    for _ in range(2):
        post(client, REC + "/event", **ref, action="rate", value=value, revision=1)
    if edit:
        post(
            client,
            REC + "/event",
            **ref,
            action="rate",
            value=edit,
            revision=2,
            from_history=True,
        )
    end = advance(monitor, monkeypatch)
    with closing(store.connect(path)) as db:
        rows, counts = bandit._rewards(db, ("recipes", "discover", 2), end)
        assert counts["observed"] == int(expected is not None)
        assert counts["positive_labels"] == (expected or 0)
        assert counts["unseen"] == 2
        if expected is not None:
            assert rows[0]["rewards"] == [expected, None, None]


def test_monitor_stops_writing_once_all_windows_close(client, tmp_path, monkeypatch):
    path = tmp_path / "simulations.sqlite"
    monitor = training.Monitor(path, ["recipes", "restaurants"])
    start(client)
    item = feed(client)[0]
    post(client, REC + "/event", id=item["id"], token=item["token"], action="$visible")
    end = advance(monitor, monkeypatch)
    with closing(store.connect(path)) as db:
        [(app, last)] = db.execute("SELECT app,end FROM coverage")
        assert app == "recipes"
        assert last < end
        rows, counts = bandit._rewards(db, ("recipes", "discover", 2), end)
        assert len(rows) == counts["observed"] == 1


def test_gap_is_not_covered(client, tmp_path, monkeypatch):
    path = tmp_path / "simulations.sqlite"
    monitor = training.Monitor(path, ["recipes"])
    start(client)
    item = feed(client)[0]
    post(client, REC + "/event", id=item["id"], token=item["token"], action="$visible")
    monitor.tick()
    end = advance(monitor, monkeypatch, gap=True)
    with closing(store.connect(path)) as db:
        rows, counts = bandit._rewards(db, ("recipes", "discover", 2), end)
        assert rows == [] and counts["coverage_unknown"] == 1


def test_upgrade_preserves_old_tokens_and_does_not_recredit_likes(
    catalogs, tmp_path, monkeypatch
):
    path = tmp_path / "simulations.sqlite"
    store.initialize(path)
    core = engine.Engine()
    app, uid = "recipes", "reader"
    dataset = catalogs[app]
    with closing(store.connect(path)) as db, db:
        engine.write_policy(
            db,
            app,
            "discover",
            {
                "revision": 1,
                "actions": {
                    "rate-4": {"kind": "state", "key": "rating", "weight": 0.65},
                    "read": {
                        "kind": "observation",
                        "reducer": "presence",
                        "weight": 0.22,
                    },
                },
            },
        )
        core.document(
            db,
            app,
            "1",
            1,
            {
                "revision": 1,
                "visibility": "public",
                "parts": [{"space_id": "taste-v1", "name": "taste", "vector": [1, 0]}],
            },
        )
        result = core.recommend(
            db,
            app,
            {
                "request_id": "old",
                "actor": recommender.actor(uid),
                "surface": "discover",
                "limit": 1,
                "eligibility": {"mode": "public"},
            },
            time.time(),
        )
        token = result["items"][0]["impression_token"]
        like = Event(id="1", token=token, action="rate", value=4, revision=1)
        recommender.record(db, app, uid, dataset, like)
        old_score = recommender.item_page(db, app, dataset, uid, token)["score"]

    create_app(tmp_path, catalogs)
    monitor = training.Monitor(path, [app])
    with closing(store.connect(path)) as db, db:
        assert recommender.item_page(db, app, dataset, uid, token)["score"] == old_score
        # One retry and one late event from a tab still showing the original pick.
        recommender.record(db, app, uid, dataset, like)
        read = Event(id="1", token=token, action="read")
        recommender.record(db, app, uid, dataset, read)
        assert [
            row[0]
            for row in db.execute(
                "SELECT policy_revision FROM events WHERE token=?", (token,)
            )
        ] == [1, 1]
        account = {"id": uid, "choices": '["Italian"]'}
        picks = recommender.recommend(core, db, app, dataset, account, "", "new")
        new = next(i["token"] for i in picks["items"] if i["id"] == "1")
        for event in [
            Event(id="1", token=new, action="$visible"),
            Event(id="1", token=new, action="rate", value=5, revision=2),
        ]:
            recommender.record(db, app, uid, dataset, event)
    end = advance(monitor, monkeypatch)
    with closing(store.connect(path)) as db:
        rows, counts = bandit._rewards(db, ("recipes", "discover", 2), end)
        assert not rows and counts["already_held"] == 1


def test_graph_upgrade_keeps_vector_only_v2_and_restarts_cleanly(
    catalogs, tmp_path, monkeypatch
):
    path = tmp_path / "simulations.sqlite"
    with monkeypatch.context() as m:
        m.setattr(catalogs["recipes"], "graph_edges", [])
        with TestClient(create_app(tmp_path, catalogs)) as previous:
            start(previous)
            old = next(item for item in feed(previous) if item["id"] == "2")
    with TestClient(create_app(tmp_path, catalogs)) as upgraded:
        post(upgraded, REC + "/login", **LOGIN)
        post(upgraded, REC + "/event", action="open", id="2", token=old["token"])
        (new,) = feed(upgraded, query="Rice 3")
        assert new["via"] == "#rice"
        post(upgraded, REC + "/event", action="$visible", id="3", token=new["token"])
        assert upgraded.get(REC + "/history").json()["learning"]["displayed"] == 1
    with closing(store.connect(path)) as db:
        assert (
            "relations-v1"
            not in engine.get_policy(db, "recipes", "discover", 2)["feed"][
                "space_weights"
            ]
        )
        assert recommender.active_revision(db, "recipes") == 3
        assert recommender.active_revision(db, "restaurants") == 2
        assert [
            tuple(row)
            for row in db.execute(
                "SELECT policy_revision,document_id FROM events WHERE token IS NOT NULL ORDER BY rowid"
            )
        ] == [(2, "2"), (3, "3")]
        generations = dict(db.execute("SELECT * FROM catalogs"))
        create_app(tmp_path, catalogs)
        assert dict(db.execute("SELECT * FROM catalogs")) == generations
        assert recommender.active_revision(db, "recipes") == 3
