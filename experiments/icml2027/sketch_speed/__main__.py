"""Reduce authenticated private JSON input to a deterministic aggregate on stdout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from . import aggregate
from ._proof import canonical, require


def _unique(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate JSON key")
    return result


def checked(path, expected):
    data = Path(path).read_bytes()
    require(sha256(data).hexdigest() == expected, "file SHA-256 mismatch")
    return json.loads(data, object_pairs_hook=_unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary", "primary_sha256", "records", "records_sha256"):
        parser.add_argument(arg)
    args = parser.parse_args()
    primary = checked(args.primary, args.primary_sha256)
    records = checked(args.records, args.records_sha256)
    print(canonical(aggregate(records, primary)).decode())


if __name__ == "__main__":
    main()
