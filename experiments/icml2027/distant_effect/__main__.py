"""Verify and render a pinned aggregate without importing NumPy."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

from . import report
from .check import require


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def read(path, digest):
    p = Path(path)
    require(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= 1 << 20,
            "expected a small aggregate file")
    raw = p.read_bytes()
    require(sha256(raw).hexdigest() == digest, "changed aggregate bytes")
    return json.loads(raw, object_pairs_hook=unique)


def main():
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--result", required=True)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    text = report(read(args.result, args.sha256))
    sys.stdout.write(text + "\nAggregate SHA-256 `" + args.sha256 + "`\n")


if __name__ == "__main__":
    main()
