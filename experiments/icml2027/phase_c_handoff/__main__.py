"""Read-only preflight by default. Only operation --dispatch can submit an allocation."""

import argparse
import json
import os
from pathlib import Path

from .operator import execute


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    modes = parser.add_subparsers(required=True)
    for mode in ("preview", "operation", "replay"):
        sub = modes.add_parser(mode, allow_abbrev=False)
        sub.add_argument("--review", required=True)
        if mode != "preview":
            sub.add_argument("--operation", required=True)
        if mode == "operation":
            sub.add_argument("--dispatch", action="store_true", dest="dispatch_job")
        if mode == "replay":
            sub.add_argument("--receipt", required=True)
            sub.add_argument("--evidence")
    result = execute(**vars(parser.parse_args(argv)))
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    return 2 if result.get("consistent") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
