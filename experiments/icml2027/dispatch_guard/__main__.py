"""Dispatch one existing controller with shared restart accounting."""

import argparse
from pathlib import Path
import sys

from ops import controller
from .admission import installed


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("target", choices=("ops", "context", "confirmation"))
    parser.add_argument("--private", type=Path, required=True)
    target = sys.argv[1:2]
    if not target or target[0] not in ("ops", "context", "confirmation"):
        parser.error("choose ops, context or confirmation first")
    if "--worker" in sys.argv:
        parser.error("admission only")
    args, _ = parser.parse_known_args()
    if sum(v == "--private" or v.startswith("--private=") for v in sys.argv) != 1:
        parser.error("supply --private exactly once")
    private = args.private.resolve()
    if args.target == "ops":
        entry = controller.main
    elif args.target == "context":
        from context_ops.__main__ import main as entry
    else:
        from confirmation_ops.__main__ import main as entry
    original = sys.argv
    try:
        sys.argv = [original[0], *original[2:]]
        with installed(private):
            entry()
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
