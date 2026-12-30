"""Start the local simulations with python -m simulations."""

import argparse
from pathlib import Path

import uvicorn

from .app import create_app
from .data import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path, default=Path(".tiny-rec/simulations"))
    parser.add_argument(
        "--movielens",
        action="store_true",
        help="Enable MovieLens Latest Small for noncommercial research",
    )
    parser.add_argument(
        "--ebnerd",
        type=Path,
        help="Path to a licensed, extracted EB-NeRD demo for local research",
    )
    args = parser.parse_args()
    print(f"Loading simulation data in {args.data}…", flush=True)
    sources = load(args.data, movielens=args.movielens, ebnerd=args.ebnerd)
    for slug, source in sources.items():
        print(f"Loaded {len(source.items)} {slug}", flush=True)
    uvicorn.run(
        create_app(args.data, sources),
        host=args.host,
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
