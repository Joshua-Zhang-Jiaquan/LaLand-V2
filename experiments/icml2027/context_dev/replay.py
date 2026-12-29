"""Rebuild the aggregate-only development report from the private score packet."""

import argparse
import json
import os
from pathlib import Path
from data import check, sha
from . import archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    report = archive.verify(args.out, args.receipt)
    verified = sha(args.out / "aggregate.json")
    if args.dest:
        check(
            not args.dest.resolve().is_relative_to(args.out.resolve()), "keep replay outside packet"
        )
        check(archive.save(args.dest, report) == verified, "aggregate readback mismatch")
    print(json.dumps(dict(aggregate_sha256=verified, checkpoints=len(report["entries"]))))


if __name__ == "__main__":
    main()
