"""A loopback-only host. The browser never receives Tiny Rec credentials."""

import hashlib
import json
import secrets
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictFloat, StrictInt
from starlette.middleware.trustedhost import TrustedHostMiddleware

from tiny_rec import engine, store

from . import recommender, training
from .data import Dataset, download

SESSION_SECONDS = 30 * 86400


class Account(BaseModel):
    name: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=6, max_length=128)


class Preferences(BaseModel):
    choices: list[str] = Field(min_length=1, max_length=30)


class Feed(BaseModel):
    query: str = Field(default="", max_length=100)
    request_id: UUID = Field(default_factory=uuid4)


class Event(BaseModel):
    token: str = Field(min_length=1, max_length=80)
    id: str
    action: Literal["$visible", "open", "read", "rate"]
    from_history: bool = False
    value: StrictInt | StrictFloat | None = None
    revision: StrictInt | None = Field(default=None, gt=0, le=2**63 - 1)


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def session_key(request, app):
    return hashlib.sha256(request.cookies.get(app, "").encode()).digest()


def create_app(root: Path, datasets: dict[str, Dataset]):
    path = root / "simulations.sqlite"
    web = FastAPI(
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=training.lifespan(path, datasets),
    )
    web.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    store.initialize(path)
    core = engine.Engine()

    @contextmanager
    def transaction():
        with closing(store.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    with transaction() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS accounts (
            app TEXT, id TEXT PRIMARY KEY, name TEXT, handle TEXT, salt BLOB, password BLOB,
            choices TEXT, UNIQUE(app,handle))""")
        db.execute("""CREATE TABLE IF NOT EXISTS sessions (
            hash BLOB PRIMARY KEY, uid TEXT REFERENCES accounts(id), expires REAL)""")
        db.execute("CREATE TABLE IF NOT EXISTS imports (app TEXT PRIMARY KEY)")
        for slug, source in datasets.items():
            recommender.publish(core, db, slug, source)

    @web.middleware("http")
    async def local_only(request: Request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and origin != str(request.base_url).rstrip("/"):
                return JSONResponse(
                    {"detail": "Cross-origin request."}, status_code=403
                )
            if (
                request.headers.get("content-type", "").split(";")[0]
                != "application/json"
            ):
                return JSONResponse({"detail": "JSON required."}, status_code=415)
        response = await call_next(request)
        response.headers["Cache-Control"] = (
            "no-store" if request.url.path.startswith("/api/") else "no-cache"
        )
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        )
        return response

    @web.exception_handler(engine.Failure)
    async def failure(_, exc):
        return JSONResponse({"detail": exc.message}, status_code=exc.status)

    def catalog(app):
        if app not in datasets:
            raise HTTPException(404, "Unknown simulation.")
        return datasets[app]

    @web.get("/api/catalogs")
    def available():
        return {slug: len(source.items) for slug, source in datasets.items()}

    @web.get("/photos/art-{doc}.jpg")
    def artwork(doc: str):
        # Only CC0 URLs selected by the adapter can be fetched. Never accept a
        # caller-supplied URL. Cache on demand, outside the SQLite transaction.
        url = catalog("art").photo_urls.get(doc)
        if not url or not doc.isdecimal():
            raise HTTPException(404, "Unknown image.")
        path = root / "photos" / f"art-{doc}.jpg"
        try:
            download(path, url, timeout=12)
        except OSError:
            raise HTTPException(503, "Image unavailable.") from None
        return FileResponse(path, media_type="image/jpeg")

    def current(db, request, app, *, optional=False):
        catalog(app)
        user = db.execute(
            """SELECT a.id,a.name,a.choices FROM accounts a JOIN sessions s ON s.uid=a.id
            WHERE a.app=? AND s.hash=? AND s.expires>?""",
            (app, session_key(request, app), time.time()),
        ).fetchone()
        if not user and not optional:
            raise HTTPException(401, "Please sign in again.")
        return user

    @web.get("/api/{app}/session")
    def session(app: str, request: Request):
        dataset = catalog(app)
        with transaction() as db:
            user = current(db, request, app, optional=True)
            return {
                "count": len(dataset.items),
                "questions": dataset.questions,
                "name": user["name"] if user else None,
                "choices": json.loads(user["choices"])
                if user and user["choices"]
                else [],
            }

    @web.post("/api/{app}/signup")
    @web.post("/api/{app}/login")
    def authenticate(app: str, body: Account, request: Request, response: Response):
        catalog(app)
        name = body.name.strip()
        if not name or not name.isprintable():
            raise HTTPException(400, "Enter a display name.")
        with transaction() as db:
            user = db.execute(
                "SELECT * FROM accounts WHERE app=? AND handle=?",
                (app, name.casefold()),
            ).fetchone()
            if request.url.path.endswith("/signup"):
                if user:
                    raise HTTPException(
                        409, "Name taken. Sign in or choose another name."
                    )
                uid, salt = uuid4().hex, secrets.token_bytes(16)
                db.execute(
                    "INSERT INTO accounts VALUES (?,?,?,?,?,?,NULL)",
                    (
                        app,
                        uid,
                        name,
                        name.casefold(),
                        salt,
                        password_hash(body.password, salt),
                    ),
                )
            else:
                if not user or not secrets.compare_digest(
                    user["password"], password_hash(body.password, user["salt"])
                ):
                    raise HTTPException(401, "Check your name and password.")
                uid = user["id"]
            token = secrets.token_urlsafe()
            db.execute(
                "DELETE FROM sessions WHERE hash=? OR expires<=?",
                (session_key(request, app), time.time()),
            )
            db.execute(
                "INSERT INTO sessions VALUES (?,?,?)",
                (
                    hashlib.sha256(token.encode()).digest(),
                    uid,
                    time.time() + SESSION_SECONDS,
                ),
            )
            response.set_cookie(
                app,
                token,
                path=f"/api/{app}",
                httponly=True,
                samesite="strict",
                max_age=SESSION_SECONDS,
            )
        return {"ok": True}

    @web.post("/api/{app}/logout")
    def logout(app: str, request: Request, response: Response):
        catalog(app)
        with transaction() as db:
            db.execute(
                "DELETE FROM sessions WHERE hash=?", (session_key(request, app),)
            )
        response.delete_cookie(app, path=f"/api/{app}")
        return {"ok": True}

    @web.post("/api/{app}/preferences")
    def preferences(app: str, body: Preferences, request: Request):
        with transaction() as db:
            uid = current(db, request, app)["id"]
            allowed = {k for group in catalog(app).questions.values() for k in group}
            if not allowed.issuperset(body.choices):
                raise HTTPException(400, "Choose one of the listed preferences.")
            db.execute(
                "UPDATE accounts SET choices=? WHERE id=?",
                (json.dumps(sorted(set(body.choices))), uid),
            )
        return {"ok": True}

    @web.post("/api/{app}/feed")
    def feed(app: str, body: Feed, request: Request):
        with transaction() as db:
            account = current(db, request, app)
            if not account["choices"]:
                raise HTTPException(409, "Choose your interests first.")
            return recommender.recommend(
                core,
                db,
                app,
                catalog(app),
                account,
                body.query.strip(),
                body.request_id.hex,
            )

    @web.get("/api/{app}/items/{token}")
    def detail(app: str, token: str, request: Request):
        with transaction() as db:
            uid = current(db, request, app)["id"]
            return recommender.item_page(db, app, catalog(app), uid, token)

    @web.post("/api/{app}/event")
    def event(app: str, body: Event, request: Request):
        with transaction() as db:
            uid = current(db, request, app)["id"]
            return recommender.record(db, app, uid, catalog(app), body)

    @web.get("/api/{app}/history")
    def history(app: str, request: Request):
        with transaction() as db:
            uid = current(db, request, app)["id"]
            result = recommender.history(db, app, uid, catalog(app))
            result["learning"] = training.progress(db, app, uid)
            return result

    if (root / "photos").exists():
        web.mount("/photos", StaticFiles(directory=root / "photos"))
    web.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True))
    return web
