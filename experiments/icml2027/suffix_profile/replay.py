"""CPU-only readback of a complete profile against four independent checkpoint pins."""

import argparse
import json
import os
from pathlib import Path
from context_dev import archive
from data import check, sha
from .receipt import verify


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--sha256", nargs=4, required=True)
    cli.add_argument("--receipt", required=True)
    cli.add_argument("--dest", type=Path)
    args = cli.parse_args(argv)
    os.umask(0o077)
    report = verify(args.out, args.receipt, args.sha256)
    aggregate = sha(args.out / "aggregate.json")
    if args.dest:
        check(
            not args.dest.resolve().is_relative_to(args.out.resolve()),
            "destination inside private packet",
        )
        check(archive.save(args.dest, report) == aggregate, "review artifact differs")
    print(json.dumps(dict(aggregate_sha256=aggregate, studies=len(report["studies"]))))


if __name__ == "__main__":
    main()
