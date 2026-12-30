"""Rebuild or verify a public development arithmetic report. No operational approval."""

from argparse import ArgumentParser
from pathlib import Path
import sys

from . import audit, verify
from .records import encode


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--clocks", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--fit", type=Path)
    cli.add_argument("--fit-sha256")
    cli.add_argument("--verify", type=Path)
    cli.add_argument("--expected")
    cli.add_argument(
        "--complete",
        action="store_true",
        help="Require 32 reports, 32 clock rows and a reproduced external projected fit",
    )
    a = cli.parse_args()
    if (a.verify is None) != (a.expected is None):
        cli.error("Provide both --verify and --expected")
    try:
        result = audit(a.clocks, a.sha256, fit=a.fit, fit_sha256=a.fit_sha256)
        if a.verify:
            verify(result, a.verify, a.expected)
    except (OSError, TypeError, ValueError, IndexError, KeyError, ArithmeticError, AttributeError):
        cli.error("Public aggregate verification failed")
    if not a.verify:
        sys.stdout.buffer.write(encode(result) + b"\n")
    return int(a.complete and (a.fit is None or result["timing"]["status"] != "projected_window"))


if __name__ == "__main__":
    sys.exit(main())
