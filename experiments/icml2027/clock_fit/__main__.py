"""Project a common timing window using only public development report timings."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .plan import plan


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--reports", type=Path, required=True)
    cli.add_argument("--runs", type=int, nargs="+", required=True)
    cli.add_argument("--anchors", type=Path)
    cli.add_argument("--sha256")
    a = cli.parse_args()
    try:
        result = plan(a.reports, a.runs, panel=a.anchors, sha256=a.sha256)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, IndexError, ValueError, OverflowError) as error:
        cli.error(str(error))
    return 0 if result["search"]["overlap"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
