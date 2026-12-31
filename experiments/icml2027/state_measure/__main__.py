"""Read one paired timing comparison and emit aggregates only."""

import argparse
import json
from pathlib import Path

from width_checks import _parse
from . import compare


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("plan", "first", "second"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pins", nargs=3, required=True, metavar=("PLAN", "FIRST", "SECOND"))
    args = parser.parse_args()
    records = (_parse(path.read_bytes()) for path in (args.plan, args.first, args.second))
    result = compare(*records, pins=args.pins)
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
