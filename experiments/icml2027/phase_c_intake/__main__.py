"""Preflight one reviewed Phase C continuation. Only operation --dispatch may create a job."""

import argparse
import json
import os
from pathlib import Path
from .operator import execute


def main(argv=None):
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, required=True)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode in ("preview", "operation", "terminal"):
        sub = modes.add_parser(mode, allow_abbrev=False)
        sub.add_argument("--approval", required=True)
        sub.add_argument("--shortlist", required=True)
        if mode != "operation":
            sub.add_argument("--name", required=True)
        else:
            sub.add_argument("--operation", required=True)
            sub.add_argument("--dispatch", action="store_true")
    kwargs = vars(cli.parse_args(argv))
    kwargs["terminal"] = kwargs.pop("mode") == "terminal"
    print(json.dumps(execute(**kwargs), allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
