"""Only the authenticated archive restorer is imported from the primary study."""

import argparse
from pathlib import Path

from .report import ARMS, header, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "pilot", "archive", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    expected = header(args.report)
    from suffix_transfer.run import restore

    inputs = {a: restore(args.root, args.pilot, args.archive, a) for a in ARMS}
    verify(expected, inputs)
    print("Matched both cache lengths, 49 paired estimates, intervals, directions and decisions.")


if __name__ == "__main__":
    main()
