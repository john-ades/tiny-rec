"""Serve recommendations, inspect decisions and manage models."""

import argparse
import json
import os
import sys
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .store import connect, initialize


def timestamp(value):
    try:
        return float(value)
    except ValueError:
        result = datetime.fromisoformat(value)
        if result.tzinfo is None:
            raise argparse.ArgumentTypeError("Include a timezone.")
        return result.timestamp()


def db_arg(p):
    p.add_argument("--db", type=Path, default=Path(".tiny-rec/service.sqlite"))


def model_args(p):
    db_arg(p)
    p.add_argument("--app", required=True)
    p.add_argument("--surface", required=True)
    p.add_argument("--revision", type=int, required=True)
    p.add_argument("--model", choices=("logistic", "vw"), default="logistic")


def main(argv=None):
    cli = argparse.ArgumentParser(prog="tiny-rec", description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    server = cmds.add_parser("serve", help="serve the v1 HTTP API")
    db_arg(server)
    server.add_argument(
        "--credentials",
        type=Path,
        help="JSON service credentials; alternatively set TINY_REC_CREDENTIALS",
    )
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    for name in ("train", "versions", "rollback", "promote"):
        sub = cmds.add_parser(name)
        model_args(sub)
        if name == "train":
            sub.add_argument("--as-of", type=timestamp)
        if name == "promote":
            sub.add_argument("--version", type=int, required=True)
    coverage = cmds.add_parser(
        "coverage", help="attest complete telemetry for a closed interval"
    )
    db_arg(coverage)
    for name in ("app", "surface"):
        coverage.add_argument("--" + name, required=True)
    coverage.add_argument("--start", type=timestamp, required=True)
    coverage.add_argument("--end", type=timestamp, required=True)
    dump = cmds.add_parser(
        "inspect",
        help="inspect an original VW decision or the inputs to a visit prediction",
    )
    model_args(dump)
    dump.add_argument("--request-id")
    dump.add_argument("--actor", help="qualified user or guest ID, e.g. user:ada")
    dump.add_argument("--document")
    dump.add_argument("--visit")
    dump.add_argument(
        "--version",
        type=int,
        help="frozen logistic version for replay; 0 uses fixed rules",
    )
    dump.add_argument("--as-of", type=timestamp)
    args = cli.parse_args(argv)
    cmd = args.command
    if cmd == "serve":
        import uvicorn

        from .api import create_app

        raw = (
            args.credentials.read_text()
            if args.credentials
            else os.environ.get("TINY_REC_CREDENTIALS")
        )
        if not raw:
            cli.error("supply --credentials FILE or TINY_REC_CREDENTIALS JSON")
        uvicorn.run(
            create_app(args.db, json.loads(raw)),
            host=args.host,
            port=args.port,
        )
        return 0
    initialize(args.db)
    as_of = getattr(args, "as_of", None)
    now = time.time() if as_of is None else as_of
    from . import bandit, learning

    with closing(connect(args.db)) as db, db:
        db.execute(
            "BEGIN IMMEDIATE"
            if cmd in {"train", "coverage", "promote", "rollback"}
            else "BEGIN"
        )
        key = (
            (args.app, args.surface, args.revision) if hasattr(args, "revision") else ()
        )
        if cmd == "coverage":
            if args.end < args.start or args.end > time.time() + 1:
                cli.error("attest only a completed interval with end >= start")
            db.execute(
                "INSERT OR IGNORE INTO coverage VALUES (?,?,?,?)",
                (args.app, args.surface, args.start, args.end),
            )
            result = {"start": args.start, "end": args.end}
        elif cmd == "inspect":
            if args.request_id:
                record = db.execute(
                    "SELECT response,audit,vw_version FROM decisions WHERE app=? AND surface=? AND policy_revision=? AND request_id=?",
                    (*key, args.request_id),
                ).fetchone()
                if not record:
                    cli.error("decision not found")
                result = {
                    "response": json.loads(record[0]),
                    "audit": json.loads(record[1]),
                    "vw_version": record[2],
                }
            elif args.actor and args.document and args.visit:
                result = learning.score_visit(
                    db,
                    *key,
                    args.actor,
                    args.document,
                    args.visit,
                    now,
                    version=args.version,
                )
            else:
                cli.error("supply --request-id or --actor, --document and --visit")
        else:
            module = learning if args.model == "logistic" else bandit
            if cmd == "train":
                result = module.train(db, *key, now)
            elif cmd == "promote":
                try:
                    result = {"active": module.promote(db, *key, args.version)}
                except ValueError as exc:
                    cli.error(str(exc))
            elif cmd == "versions":
                result = module.versions(db, *key)
            else:
                result = {"active": module.rollback(db, *key)}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
