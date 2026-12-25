"""HTTP contract and authentication for a trusted application backend."""

import time
from functools import lru_cache
from importlib.resources import files

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from jsonschema import Draft202012Validator, FormatChecker
from starlette.concurrency import run_in_threadpool

from . import adaptive, engine
from .store import connect, initialize, packed

CONTRACT = yaml.safe_load(files("tiny_rec").joinpath("openapi.yaml").read_text())


@lru_cache
def validator(name):
    # Keep component references relative to the OpenAPI document root.
    return Draft202012Validator(
        {"$ref": "#/components/schemas/" + name, "components": CONTRACT["components"]},
        format_checker=FormatChecker(),
    )


def create_app(db_path, credentials, clock=None):
    initialize(db_path)
    core = engine.Engine()
    now = clock or time.time

    api = FastAPI(title="Tiny Rec", lifespan=adaptive.lifespan(db_path, now))
    api.openapi = lambda: CONTRACT

    @api.exception_handler(engine.Failure)
    async def error(_, exc):
        return JSONResponse(
            status_code=exc.status, content={"code": exc.code, "message": exc.message}
        )

    def authenticate(req, scope):
        prefix, _, token = req.headers.get("authorization", "").partition(" ")
        auth = credentials.get(token) if prefix.lower() == "bearer" and token else None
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

    async def payload(req, schema):
        try:
            data = await req.json()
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
            raise engine.Failure(
                400, "invalid_request", f"Invalid {path} ({err.validator})."
            )
        return data

    def tx(fn, *args):
        db = connect(db_path)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                return fn(db, *args)
        finally:
            db.close()

    @api.put("/v1/documents/{document_id}")
    async def document(document_id: str, request: Request):
        auth = authenticate(request, "catalog")
        b = await payload(request, "DocumentWrite")
        return await run_in_threadpool(
            tx, core.document, auth["app"], document_id, b["revision"], b, now()
        )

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
            tx, core.document, auth["app"], document_id, revision, None
        )

    @api.put("/v1/surfaces/{surface}/policy")
    async def policy(surface: str, request: Request):
        auth = authenticate(request, "policy")
        b = await payload(request, "PolicyWrite")
        return await run_in_threadpool(tx, engine.write_policy, auth["app"], surface, b)

    @api.post("/v1/recommend")
    async def recommend(request: Request):
        auth = authenticate(request, "recommend")
        b = await payload(request, "RecommendRequest")
        return await run_in_threadpool(tx, core.recommend, auth["app"], b, now())

    @api.post("/v1/events")
    async def events(request: Request):
        auth = authenticate(request, "events")
        b = await payload(request, "EventBatch")
        return await run_in_threadpool(
            tx, engine.ingest, auth["app"], b, auth["scopes"], now()
        )

    return api
