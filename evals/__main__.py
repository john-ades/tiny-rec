"""Local, read-only evaluations. No experiment, training or promotion in the source DB."""

import argparse
import json
import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from tiny_rec.cli import ivf_arg, timestamp


def read(path):
    if path is None:
        return None
    obj = json.loads(path.read_text())
    if not isinstance(obj, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return obj


def check(report, rules):
    """Absolute thresholds. Unknown metrics are never passing evidence."""
    checks = {}
    for key, bounds in rules.items():
        if (
            not isinstance(bounds, dict)
            or not bounds
            or set(bounds) - {"min", "max"}
            or any(
                type(b) not in (float, int) or not math.isfinite(b)
                for b in bounds.values()
            )
            or bounds.get("min", -math.inf) > bounds.get("max", math.inf)
        ):
            raise ValueError(f"invalid gate for {key}")
        node = report
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        valid = (
            isinstance(node, (float, int))
            and not isinstance(node, bool)
            and math.isfinite(node)
        )
        checks[key] = {
            "value": node,
            "bounds": bounds,
            "pass": valid
            and bounds.get("min", -math.inf) <= node <= bounds.get("max", math.inf),
        }
    return {
        "checks": checks,
        "pass": bool(checks) and all(v["pass"] for v in checks.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    for cmd in (
        "report",
        "bench",
        "train-cost",
        "cases",
        "hybrid",
        "graph",
        "adaptive",
        "signals",
        "ratings",
    ):
        sub = cmds.add_parser(cmd)
        sub.add_argument("--output", type=Path)
        sub.add_argument("--plot", type=Path)
        sub.add_argument("--gates", type=Path)
        if cmd in {"report", "train-cost", "signals"}:
            sub.add_argument("--db", type=Path, required=True)
            sub.add_argument("--app", required=True)
            sub.add_argument("--surface", required=True)
            sub.add_argument("--revision", type=int, required=True)
            sub.add_argument("--as-of", type=timestamp, default=time.time())
        if cmd == "signals":
            sub.add_argument(
                "--vw-mode", choices=("signals", "personal"), default="signals"
            )
            sub.add_argument("--train-end", type=timestamp, required=True)
        elif cmd == "adaptive":
            sub.add_argument(
                "--split", choices=["validation", "test"], default="validation"
            )
        elif cmd == "ratings":
            sub.add_argument("--input", type=Path, required=True)
            sub.add_argument(
                "--split", choices=("validation", "test"), default="validation"
            )
        elif cmd == "report":
            sub.add_argument("--since", type=timestamp)
            sub.add_argument("--judgments", type=Path)
            sub.add_argument("--references", type=Path)
            sub.add_argument("--targets", type=Path)
            sub.add_argument("--train-end", type=timestamp)
            sub.add_argument("--margin", type=float)
        elif cmd == "bench":
            ivf_arg(sub)
            sub.add_argument(
                "--fast-load",
                action="store_true",
                help="batch local writes and use host groups and a seeded feed",
            )
            sub.add_argument("--documents", type=int, default=100)
            sub.add_argument("--requests", type=int, default=25)
            sub.add_argument("--limit", type=int, default=10)
            sub.add_argument("--workers", type=int, default=1)
            sub.add_argument("--granite", action="store_true")
            sub.add_argument("--dimensions", type=int, default=384)
            sub.add_argument("--terms", type=int, default=0)
            sub.add_argument("--rows", type=int, default=0)
            sub.add_argument(
                "--edges-per-doc",
                type=int,
                default=0,
                help="directed outgoing graph edges per document (default 0)",
            )
            sub.add_argument(
                "--retrieval-mode", choices=["cascade", "exact"], default="cascade"
            )
        elif cmd == "cases":
            sub.add_argument(
                "--input", type=Path, default=Path(__file__).with_name("cases.json")
            )
    args = parser.parse_args(argv)
    try:
        for path in (args.output, args.plot):
            if path is not None and path.exists():
                parser.error(f"output already exists: {path}")
        if (
            args.output is not None
            and args.plot
            and args.output.resolve() == args.plot.resolve()
        ):
            parser.error("use distinct output paths")
        if args.command == "bench":
            from .bench import benchmark

            report = benchmark(
                args.documents,
                args.requests,
                args.limit,
                args.workers,
                args.granite,
                dimensions=args.dimensions,
                terms=args.terms,
                rows=args.rows,
                edges_per_doc=args.edges_per_doc,
                retrieval_mode=args.retrieval_mode,
                ivf_min_docs=args.ivf_min_docs,
                fast_load=args.fast_load,
            )
        elif args.command == "adaptive":
            from .adaptive import run as adaptive_run

            report = adaptive_run(args.split)
        elif args.command == "hybrid":
            from .hybrid import run as hybrid_run

            report = hybrid_run()
        elif args.command == "graph":
            from .graph import run as graph_run

            report = graph_run()
        elif args.command == "ratings":
            from .ratings import run as ratings_run

            report = ratings_run(args.input, args.split)
        elif args.command == "cases":
            from .cases import run

            report = run(read(args.input))
        else:
            scope = (args.app, args.surface, args.revision)
            if not math.isfinite(args.as_of) or args.as_of > time.time() + 1:
                parser.error("--as-of must be finite and not in the future")
            with closing(
                sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
            ) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA query_only=ON")
                if args.command == "signals":
                    from .signals import evaluate as evaluate_signals

                    db.execute("BEGIN")
                    report = evaluate_signals(
                        db, scope, args.train_end, args.as_of, mode=args.vw_mode
                    )
                elif args.command == "report":
                    from .ledger import evaluate

                    if (
                        args.since is not None
                        and not -math.inf < args.since <= args.as_of
                    ):
                        parser.error("invalid --since")
                    if (
                        args.train_end is not None
                        and not -math.inf < args.train_end < args.as_of
                    ):
                        parser.error("invalid --train-end")
                    if args.margin is not None and not 0 <= args.margin < math.inf:
                        parser.error("invalid --margin")
                    db.execute("BEGIN")
                    report = evaluate(
                        db,
                        scope,
                        args.as_of,
                        since=args.since,
                        judgments=read(args.judgments),
                        references=read(args.references),
                        targets=read(args.targets),
                        train_end=args.train_end,
                        margin=args.margin,
                    )
                else:
                    from .bench import training

                    report = training(db, scope, args.as_of)
        if args.gates:
            report["gates"] = check(report, read(args.gates))
        content = json.dumps(report, indent=2, allow_nan=False)
        if args.plot:
            from .plot import draw

            draw(report, args.command, args.plot)
        if args.output:
            with args.output.open("x") as f:
                f.write(content + "\n")
        else:
            print(content)
        return 0 if report.get("gates", {}).get("pass", True) else 1
    except (TypeError, ValueError, OSError, sqlite3.Error, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
