"""Compare online page probes on one verified 16K development screen."""

from argparse import ArgumentParser
import json
from pathlib import Path
from query_replay.binding import SLOTS

from .diagnostic import run


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--slot", required=True, type=int, choices=tuple(SLOTS))
    cli.add_argument("--sha256", required=True, help="Independent public report SHA-256")
    cli.add_argument("--checkpoint", required=True, type=Path)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--coverage", type=Path)
    cli.add_argument("--coverage-sha256")
    a = cli.parse_args()
    if (a.coverage is None) != (a.coverage_sha256 is None):
        cli.error("Supply both --coverage and --coverage-sha256")
    result = run(
        a.slot,
        a.sha256,
        a.checkpoint,
        a.data,
        coverage=a.coverage,
        coverage_sha256=a.coverage_sha256,
    )
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
