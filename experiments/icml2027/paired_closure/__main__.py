"""Offline six-arm training audit. Export only case-free measurements to a new file."""

import argparse
import json
import os
from pathlib import Path

from data import check
from finalist_dev.records import _json
from long_training import contract as c

from .export import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("vault", "results", "review", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--expected", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    vault, results = (p.resolve(strict=True) for p in (args.vault, args.results))
    check(
        vault.is_dir()
        and results.is_dir()
        and not vault.is_relative_to(results)
        and not results.is_relative_to(vault)
        and not any(args.out.resolve().is_relative_to(p) for p in (vault, results)),
        "separate vault, results and output required",
    )
    report = replay(vault, results, _json(args.review.read_bytes()), expected=args.expected).report
    pin = c.digest(report)
    with args.out.open("xb") as out:
        out.write(c.canonical(report))
    c.checked_plan(args.out, pin)
    print(json.dumps(dict(report_sha256=pin, training_only=True, review_required=True)))


if __name__ == "__main__":
    main()
