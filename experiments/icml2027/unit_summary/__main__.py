"""Read one externally pinned aggregate and print its recomputed Markdown."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

from . import render


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return dict(pairs)


def read(path, pin):
    limit = 256 * 1024
    with Path(path).open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != pin:
        raise ValueError("invalid aggregate commitment or length")
    return render(json.loads(data.decode("utf8"), object_pairs_hook=_unique))


def main():
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("path", type=Path)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    try:
        text = read(args.path, args.sha256)
    except (OSError, ValueError, RecursionError):
        cli.error("unverified D2 aggregate")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
