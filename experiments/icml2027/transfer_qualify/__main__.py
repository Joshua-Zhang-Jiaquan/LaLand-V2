"""Synthetic calibration only. No command issues a permit, selects models or launches jobs."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from . import protocol as p


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("identify", allow_abbrev=False)
    for action in ("run", "assemble", "verify"):
        sub = commands.add_parser(action, allow_abbrev=False)
        sub.add_argument("--root", required=True, type=Path)
        sub.add_argument("--permit", required=True, type=Path)
        sub.add_argument("--permit-sha256", required=True)
        if action == "run":
            sub.add_argument("--role", required=True, choices=p.ROLES)
            sub.add_argument("--mode", required=True, choices=p.MODES)
        else:
            for slot in p.SLOTS:
                sub.add_argument("--" + slot, required=True, dest=slot)
            if action == "verify":
                sub.add_argument("--calibration-sha256", required=True)
    args = parser.parse_args(argv)
    if args.action == "identify":
        result = p.software()
    elif args.action == "run":
        from .worker import run

        result = run(args.root, args.permit, args.permit_sha256, args.role, args.mode)
    else:
        from .verify import offline

        result = offline(
            args.root,
            args.permit,
            args.permit_sha256,
            {k: getattr(args, k) for k in p.SLOTS},
            getattr(args, "calibration_sha256", None),
        )
    if result is not None:
        print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        frames = [
            x
            for x in traceback.extract_tb(exc.__traceback__)
            if Path(x.filename).parent.name == "transfer_qualify"
        ]
        loc = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "unknown"
        print("transfer_qualify failed", loc, type(exc).__name__, file=sys.stderr, flush=True)
        raise SystemExit(1) from None
