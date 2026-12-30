"""HTTP contract and authentication for a trusted application backend."""

import json
import sqlite3
import time
from contextlib import closing, contextmanager
from functools import lru_cache
from importlib.resources import files

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from jsonschema import Draft202012Validator, FormatChecker
from starlette.concurrency import run_in_threadpool

from . import adaptive, engine, retrieval
from .store import connect, initialize, packed

CONTRACT = yaml.safe_load(files("tiny_rec").joinpath("openapi.yaml").read_text())
VALID_SCOPES = frozenset(
    {"catalog", "policy", "recommend", "events", "outcomes", "profiles"}
)
MAX_BODY_BYTES = 16 * 1024 * 1024


@lru_cache
def validator(name):
    # Keep component references relative to the OpenAPI document root.
    return Draft202012Validator(
        {"$ref": "#/components/schemas/" + name, "components": CONTRACT["components"]},
        format_checker=FormatChecker(),
    )


def _normalize_credentials(credentials):
    if not isinstance(credentials, dict) or not credentials:
        raise ValueError("Credentials must be a nonempty mapping of bearer tokens.")
    normalized = {}
    for token, entry in credentials.items():
        if (
            not isinstance(token, str)
            or not token
            or any(c.isspace() for c in token)
            or not isinstance(entry, dict)
        ):
            raise ValueError(
                "Each credential token must be a non-whitespace string mapping to an object."
            )
        app_id = entry.get("app")
        scopes = entry.get("scopes")
        if not isinstance(app_id, str) or not app_id:
            raise ValueError("Each credential must specify a nonempty string 'app'.")
        if not isinstance(scopes, (list, tuple, set, frozenset)) or any(
            not isinstance(s, str) or s not in VALID_SCOPES for s in scopes
        ):
            raise ValueError(
                f"Credential scopes for app '{app_id}' must be a list from {sorted(VALID_SCOPES)}."
            )
        normalized[token] = {"app": app_id, "scopes": frozenset(scopes)}
    return normalized


def create_app(
    db_path,
    credentials,
    clock=None,
    *,
    max_body_bytes=MAX_BODY_BYTES,
    vector_dtype: engine.VectorDType = "float16",
    ivf_min_docs: int = retrieval.DEFAULT_IVF_MIN_DOCS,
):
    if max_body_bytes <= 0:
        raise ValueError("max_body_bytes must be positive.")
    auth_table = _normalize_credentials(credentials)
    core = engine.Engine(vector_dtype=vector_dtype, ivf_min_docs=ivf_min_docs)
    initialize(db_path)
    now = clock or time.time

    api = FastAPI(title="Tiny Rec", lifespan=adaptive.lifespan(db_path, now))
    api.openapi = lambda: CONTRACT

    @api.get("/healthz", include_in_schema=False)
    async def healthz():
        def check():
            with handle_busy(), closing(open_db()) as db:
                db.execute("SELECT 1").fetchone()
            return {"status": "ok"}

        return await run_in_threadpool(check)

    @api.exception_handler(engine.Failure)
    async def error(_, exc):
        return JSONResponse(
            status_code=exc.status, content={"code": exc.code, "message": exc.message}
        )

    def authenticate(req, scope):
        prefix, _, token = req.headers.get("authorization", "").partition(" ")
        auth = auth_table.get(token) if prefix.lower() == "bearer" and token else None
        if not auth:
            raise engine.Failure(
                401, "unauthenticated", "A valid application credential is required."
            )
        if scope not in auth["scopes"]:
            raise engine.Failure(
                403,
                "forbidden",
                "This credential cannot perform the requested operation.",
            )
        return auth

    async def read_raw(req: Request) -> bytes:
        cl = req.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > max_body_bytes:
                    raise engine.Failure(
                        400,
                        "payload_too_large",
                        f"Request body exceeds {max_body_bytes} bytes.",
                    )
            except ValueError:
                pass
        chunks = bytearray()
        async for chunk in req.stream():
            chunks.extend(chunk)
            if len(chunks) > max_body_bytes:
                raise engine.Failure(
                    400,
                    "payload_too_large",
                    f"Request body exceeds {max_body_bytes} bytes.",
                )
        return bytes(chunks)

    def parse_payload(raw: bytes, schema: str):
        try:
            data = json.loads(raw)
            packed(data)  # reject nonfinite or overflowed JSON numbers
        except (ValueError, UnicodeError, OverflowError):
            raise engine.Failure(
                400, "invalid_json", "Expected finite JSON values."
            ) from None
        # Legacy payloads may only replay a matching committed fingerprint.
        if (
            schema == "DocumentWrite"
            and isinstance(data, dict)
            and isinstance(data.get("parts"), list)
            and any(isinstance(p, dict) and "text" in p for p in data["parts"])
        ):
            if type(data.get("revision")) is int and 0 < data["revision"] <= 2**63 - 1:
                return data
            raise engine.Failure(400, "invalid_request", "Expected a valid revision.")
        err = next(validator(schema).iter_errors(data), None)
        if err is not None:
            path = ".".join(str(k) for k in err.absolute_path) or "body"
            code = "invalid_edge" if schema == "EdgeBatch" else "invalid_request"
            raise engine.Failure(400, code, f"Invalid {path} ({err.validator}).")
        return data

    def open_db():
        try:
            return connect(db_path)
        except sqlite3.OperationalError:
            raise engine.Failure(
                503,
                "unavailable",
                "Storage is temporarily unavailable; preserve IDs on retry.",
            ) from None

    @contextmanager
    def handle_busy():
        try:
            yield
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" in msg or "busy" in msg:
                raise engine.Failure(
                    503,
                    "unavailable",
                    "Storage is temporarily busy; preserve IDs on retry.",
                ) from None
            raise

    def tx(fn, *args):
        with handle_busy(), closing(open_db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return fn(db, *args)

    @api.put("/v1/documents/{document_id}")
    async def document(document_id: str, request: Request):
        auth = authenticate(request, "catalog")
        raw = await read_raw(request)

        def run():
            b = parse_payload(raw, "DocumentWrite")
            return tx(
                core.document, auth["app"], document_id, b["revision"], b, now()
            )

        return await run_in_threadpool(run)

    @api.delete("/v1/documents/{document_id}")
    async def withdraw(document_id: str, request: Request):
        auth = authenticate(request, "catalog")
        try:
            revision = int(request.query_params["revision"])
            if not (1 <= revision <= 2**63 - 1):
                raise ValueError()
        except (KeyError, ValueError):
            raise engine.Failure(
                400, "invalid_revision", "Supply a positive integer revision."
            ) from None
        return await run_in_threadpool(
            tx, core.document, auth["app"], document_id, revision, None, now()
        )

    @api.post("/v1/edges")
    async def edges(request: Request):
        auth = authenticate(request, "catalog")
        raw = await read_raw(request)

        def run():
            b = parse_payload(raw, "EdgeBatch")
            return tx(core.edges, auth["app"], b, now())

        return await run_in_threadpool(run)

    @api.put("/v1/surfaces/{surface}/policy")
    async def policy(surface: str, request: Request):
        auth = authenticate(request, "policy")
        raw = await read_raw(request)

        def run():
            b = parse_payload(raw, "PolicyWrite")
            return tx(engine.write_policy, auth["app"], surface, b)

        return await run_in_threadpool(run)

    @api.post("/v1/recommend")
    async def recommend(request: Request):
        auth = authenticate(request, "recommend")
        raw = await read_raw(request)

        def run():
            b = parse_payload(raw, "RecommendRequest")
            with handle_busy():
                return core.recommend_concurrent(open_db, auth["app"], b, now())

        return await run_in_threadpool(run)

    @api.post("/v1/events")
    async def events(request: Request):
        auth = authenticate(request, "events")
        raw = await read_raw(request)

        def run():
            b = parse_payload(raw, "EventBatch")
            return tx(engine.ingest, auth["app"], b, auth["scopes"], now())

        return await run_in_threadpool(run)

    @api.delete("/v1/profiles")
    async def delete_profile(request: Request):
        auth = authenticate(request, "profiles")
        kinds = request.query_params.getlist("kind")
        ids = request.query_params.getlist("id")
        if len(kinds) != 1 or kinds[0] not in ("user", "guest"):
            raise engine.Failure(
                400, "invalid_request", "Supply kind as 'user' or 'guest'."
            )
        if len(ids) != 1 or not ids[0]:
            raise engine.Failure(400, "invalid_request", "Supply a nonempty actor id.")
        actor = {"kind": kinds[0], "id": ids[0]}
        return await run_in_threadpool(tx, engine.delete_profile, auth["app"], actor)

    return api
