"""Print only the complete development aggregate."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .binding import SLOTS
from .replay import run


def main():
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--slot", required=True, type=int, choices=tuple(SLOTS))
    cli.add_argument("--sha256", required=True, help="independently recorded public report SHA-256")
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--data", required=True, type=Path)
    args = cli.parse_args()
    result = run(args.slot, args.sha256, args.checkpoint, args.data)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
