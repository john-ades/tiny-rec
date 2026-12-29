"""Serve recommendations, inspect decisions and manage models."""

import argparse
import json
import math
import os
import sys
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

from . import __version__
from .retrieval import DEFAULT_IVF_MIN_DOCS
from .store import connect, initialize, loads


def timestamp(value):
    try:
        return float(value)
    except ValueError:
        result = datetime.fromisoformat(value)
        if result.tzinfo is None:
            raise argparse.ArgumentTypeError("Include a timezone.") from None
        return result.timestamp()


def db_arg(p):
    p.add_argument("--db", type=Path, default=Path(".tiny-rec/service.sqlite"))


def ivf_arg(p):
    def threshold(value):
        parsed = int(value)
        if parsed < 1:
            raise argparse.ArgumentTypeError("expected a positive document count")
        return parsed

    p.add_argument(
        "--ivf-min-docs",
        type=threshold,
        default=DEFAULT_IVF_MIN_DOCS,
        help="minimum single-part dense space size for IVF (default %(default)s)",
    )


def model_args(p):
    db_arg(p)
    p.add_argument("--app", required=True)
    p.add_argument("--surface", required=True)
    p.add_argument("--revision", type=int, required=True)
    p.add_argument("--model", choices=("logistic", "vw"), default="logistic")


def main(argv=None):
    cli = argparse.ArgumentParser(prog="tiny-rec", description=__doc__)
    cli.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    cmds = cli.add_subparsers(dest="command", required=True)
    server = cmds.add_parser("serve", help="serve the v1 HTTP API")
    db_arg(server)
    ivf_arg(server)
    server.add_argument(
        "--credentials",
        type=Path,
        help="JSON service credentials; alternatively set TINY_REC_CREDENTIALS",
    )
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument(
        "--vector-dtype",
        choices=("float16", "float32"),
        default="float16",
        help="in-memory dense/multivector matrix precision (default: float16)",
    )
    migrate = cmds.add_parser(
        "claim-legacy",
        help="assign one verified 384-dimensional space to all unidentified live items in this app",
    )
    db_arg(migrate)
    migrate.add_argument("--app", required=True)
    migrate.add_argument("--space-id", required=True)
    help_map = {
        "train": "fit a candidate logistic scorer or VW model on closed windows",
        "versions": "list trained model versions and the active version",
        "rollback": "revert to the parent model version and freeze automation",
        "promote": "activate a validated model version",
    }
    for name, summary in help_map.items():
        sub = cmds.add_parser(name, help=summary)
        model_args(sub)
        if name == "train":
            sub.add_argument("--as-of", type=timestamp)
            sub.add_argument(
                "--vw-mode",
                choices=("ccb", "signals", "personal"),
                help="VW conditional bandit (default) or shared (signals) or reader-specific (personal) action predictor",
            )
        if name == "promote":
            sub.add_argument("--version", type=int, required=True)
    adaptive_help = {
        "learning-status": "report adaptive VW training, validation, and trial status",
        "freeze": "pause adaptive VW updates and cancel any running trial",
        "resume": "re-enable adaptive VW updates for a dense-first surface",
    }
    for name, summary in adaptive_help.items():
        sub = cmds.add_parser(name, help=summary)
        db_arg(sub)
        sub.add_argument("--app", required=True)
        sub.add_argument("--surface", required=True)
        sub.add_argument("--revision", type=int, required=True)
    gc = cmds.add_parser(
        "prune",
        help="purge expired decisions, inventories and edge tombstones, or compact retained audits",
    )
    db_arg(gc)
    gc.add_argument(
        "--retention-days",
        type=float,
        default=30.0,
        help="retain decisions and edge tombstones from the last N days (minimum 1, default 30)",
    )
    gc.add_argument("--app", help="restrict pruning and compaction to one app namespace")
    gc.add_argument("--as-of", type=timestamp, help="reference timestamp (defaults to now)")
    gc.add_argument(
        "--compact-audits",
        action="store_true",
        help="zlib-compress retained decision audit records older than 24 hours",
    )
    gc.add_argument(
        "--vacuum",
        action="store_true",
        help="checkpoint WAL and VACUUM the database file after pruning",
    )
    gc.add_argument(
        "--dry-run",
        action="store_true",
        help="report counts without modifying the database",
    )
    erase = cmds.add_parser(
        "delete-profile",
        help="erase all stored profile state, events, decisions, and trial enrollments for an actor",
    )
    db_arg(erase)
    erase.add_argument("--app", required=True)
    erase.add_argument(
        "--actor",
        required=True,
        help="qualified user or guest ID, e.g. user:ada or guest:anon-1",
    )
    erase.add_argument(
        "--vacuum",
        action="store_true",
        help="checkpoint WAL and VACUUM the database file after erasure",
    )
    erase.add_argument(
        "--dry-run",
        action="store_true",
        help="report per-table row counts without modifying the database",
    )
    coverage = cmds.add_parser(
        "coverage", help="attest complete telemetry for a closed interval"
    )
    db_arg(coverage)
    for name in ("app", "surface"):
        coverage.add_argument("--" + name, required=True)
    coverage.add_argument(
        "--all-channels-revision",
        type=int,
        help="also attest complete organic and recommendation outcomes across the app for this experiment revision",
    )
    coverage.add_argument("--start", type=timestamp, required=True)
    coverage.add_argument("--end", type=timestamp, required=True)
    dump = cmds.add_parser(
        "inspect",
        help="inspect an original decision or the inputs to a visit prediction",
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

        try:
            raw = (
                args.credentials.read_text()
                if args.credentials
                else os.environ.get("TINY_REC_CREDENTIALS")
            )
        except OSError as exc:
            cli.error(f"unable to read credentials file: {exc}")
        if not raw:
            cli.error("supply --credentials FILE or TINY_REC_CREDENTIALS JSON")
        try:
            creds = json.loads(raw)
            app = create_app(
                args.db,
                creds,
                vector_dtype=args.vector_dtype,
                ivf_min_docs=args.ivf_min_docs,
            )
        except ValueError as exc:
            cli.error(f"invalid credentials configuration: {exc}")
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
        )
        return 0
    if cmd == "delete-profile":
        from .maintenance import delete_profile

        try:
            result = delete_profile(
                args.db,
                app=args.app,
                actor=args.actor,
                vacuum=args.vacuum,
                dry_run=args.dry_run,
            )
        except ValueError as exc:
            cli.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    if cmd == "prune":
        from .maintenance import prune

        if not math.isfinite(args.retention_days) or args.retention_days < 1.0:
            cli.error("--retention-days must be finite and at least 1")
        if args.as_of is not None and not -math.inf < args.as_of <= time.time() + 1:
            cli.error("--as-of must be finite and not in the future")
        try:
            result = prune(
                args.db,
                now=args.as_of,
                retention_seconds=args.retention_days * 86400.0,
                app=args.app,
                compact_audits=args.compact_audits,
                vacuum=args.vacuum,
                dry_run=args.dry_run,
            )
        except ValueError as exc:
            cli.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    if cmd == "train":
        if args.vw_mode and args.model != "vw":
            cli.error("--vw-mode requires --model vw")
        if args.as_of is not None and not -math.inf < args.as_of <= time.time() + 1:
            cli.error("--as-of must be finite and not in the future")
    initialize(args.db)
    if cmd == "claim-legacy":
        from .vectors import claim_legacy

        with closing(connect(args.db)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            try:
                count = claim_legacy(db, args.app, args.space_id)
            except ValueError as exc:
                cli.error(str(exc))
        print(json.dumps({"updated": count}))
        return 0
    as_of = getattr(args, "as_of", None)
    now = time.time() if as_of is None else as_of
    from . import bandit, learning, rollout

    with closing(connect(args.db)) as db, db:
        db.execute(
            "BEGIN IMMEDIATE"
            if cmd in {"train", "coverage", "promote", "rollback", "freeze", "resume"}
            else "BEGIN"
        )
        key = args.app, args.surface, getattr(args, "revision", None)
        if cmd in {"learning-status", "freeze", "resume"}:
            if cmd != "learning-status" and not rollout.state(db, key):
                cli.error("This policy revision has no automatic learner.")
            if cmd == "freeze":
                rollout.freeze(db, key)
            elif cmd == "resume":
                active = rollout.load(db, key, bandit._active(db, key))
                if active and not json.loads(active["diagnostics"]).get("automatic"):
                    cli.error(
                        "Roll back the manual VW ranker before resuming automation."
                    )
                db.execute(
                    f"UPDATE adaptive_state SET frozen=0 WHERE {rollout.WHERE}", key
                )
            result = rollout.status(db, key)
        elif cmd == "coverage":
            if (
                not math.isfinite(args.start)
                or not math.isfinite(args.end)
                or args.end < args.start
                or args.end > time.time() + 1
            ):
                cli.error("attest only a completed interval with end >= start")
            db.execute(
                "INSERT OR IGNORE INTO coverage VALUES (?,?,?,?)",
                (args.app, args.surface, args.start, args.end),
            )
            result = {"start": args.start, "end": args.end}
            if args.all_channels_revision is not None:
                scope = (args.app, args.surface, args.all_channels_revision)
                policy = db.execute(
                    "SELECT body FROM policies WHERE app=? AND surface=? AND revision=?",
                    scope,
                ).fetchone()
                if not policy or (
                    "experiment" not in json.loads(policy[0])
                    and not rollout.state(db, scope)
                ):
                    cli.error(
                        "all-channel coverage requires an experiment or adaptive revision"
                    )
                db.execute(
                    "INSERT OR IGNORE INTO experiment_coverage VALUES (?,?,?,?,?)",
                    (*scope, args.start, args.end),
                )
                result["all_channels_revision"] = args.all_channels_revision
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
                    "audit": loads(record[1]),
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
                result = (
                    bandit.train(db, *key, now, mode=args.vw_mode or "ccb")
                    if args.model == "vw"
                    else learning.train(db, *key, now)
                )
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
