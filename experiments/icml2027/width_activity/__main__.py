"""Compare synchronized cycle-four profiles on a frozen offline log snapshot."""

import argparse
import csv
import json
from pathlib import Path
from . import WIDER, compare

cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
cli.add_argument("--root", type=Path, required=True)
cli.add_argument("--arm", choices=("F1", "F2", "H1", "H2"), required=True)
cli.add_argument("--width", type=int, choices=sorted(WIDER), required=True)
cli.add_argument("--boundary", type=Path)
cli.add_argument("--sha256")
args = cli.parse_args()
try:
    result = compare(args.root, args.arm, args.width, boundary=args.boundary, expected=args.sha256)
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, csv.Error):
    cli.exit(2, "Profile comparison failed validation.\n")
