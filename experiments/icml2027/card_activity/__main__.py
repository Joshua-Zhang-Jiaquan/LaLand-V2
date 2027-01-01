"""Analyze one verified width or check an aggregate against the public evidence."""

import argparse
import csv
import json
from pathlib import Path

from .report import ROLES, extract, verify, w, width_checks


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    inputs = cli.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--root", type=Path)
    inputs.add_argument("--verify", type=Path)
    cli.add_argument("--arm", choices=ROLES)
    cli.add_argument("--width", type=int, choices=sorted(w.WIDER))
    cli.add_argument("--sha256")
    args = cli.parse_args()
    if (args.root is not None and None in (args.arm, args.width)) or (
        args.verify is not None and (args.arm is not None or args.width is not None)
    ):
        cli.error("Use --arm and --width only with --root and supply both.")
    try:
        if args.verify is None:
            report = extract(args.root, args.arm, args.width, expected=args.sha256)
        else:
            report = verify(width_checks._parse(args.verify.read_bytes()), expected=args.sha256)
        print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))
    except (OSError, csv.Error, ValueError, TypeError, IndexError, KeyError, OverflowError):
        cli.exit(2, "Activity summary failed validation.\n")


if __name__ == "__main__":
    main()
