"""Verify a pinned canonical aggregate and print its Markdown reproduction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from . import canonical, render


def read(path, pin):
    limit = 256 * 1024
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or sha256(raw).hexdigest() != pin:
        raise ValueError("wrong aggregate digest or length")
    obj = json.loads(raw.decode("utf-8"))
    if canonical(obj) + b"\n" != raw:
        raise ValueError("noncanonical evidence")
    return render(obj)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    try:
        sys.stdout.write(read(args.path, args.sha256))
    except (OSError, ValueError, RecursionError, OverflowError):
        parser.error("unverified component evidence")


if __name__ == "__main__":
    main()
