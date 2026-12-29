"""Run exactly one approved synthetic qualification, or replay its CPU evidence."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="action", required=True)
    for action in ("run", "verify"):
        sub = commands.add_parser(action, allow_abbrev=False)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--release-sha256", required=True)
        if action == "verify":
            sub.add_argument("--expected", required=True)
    args = cli.parse_args()
    os.umask(0o077)
    if args.action == "run":
        from .worker import run

        result = run(args.out, args.release_sha256)
    else:
        from .verify import replay

        result = replay(args.out, expected=args.expected, release_sha256=args.release_sha256)
    if result is not None:
        print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        frames = [
            f
            for f in traceback.extract_tb(exc.__traceback__)
            if Path(f.filename).parent.name == "confirmation_qualify"
        ]
        where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown"
        print(
            "confirmation_qualify failed", where, type(exc).__name__, file=sys.stderr, flush=True
        )
        sys.exit(1)
