"""Dry by default. Authorize exactly one operation or inspect a settled interval."""

import argparse
import json
import os
from pathlib import Path

from . import ledger


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("private", "pilot"):
        cli.add_argument("--" + key, required=True, type=Path)
    modes = cli.add_subparsers(dest="action", required=True)
    for mode in ("operation", "inspect"):
        sub = modes.add_parser(mode, allow_abbrev=False)
        for key in ("commit", "authorization", "operation"):
            sub.add_argument("--" + key, required=True)
        if mode == "operation":
            sub.add_argument("--submit", action="store_true")
        else:
            sub.add_argument("--attempt", required=True)
            sub.add_argument("--acknowledgement", required=True)
            sub.add_argument("--evidence")
    return cli


if __name__ == "__main__":
    os.umask(0o077)
    print(
        json.dumps(
            ledger.dispatch(parser().parse_args()), sort_keys=True, allow_nan=False, indent=2
        )
    )
