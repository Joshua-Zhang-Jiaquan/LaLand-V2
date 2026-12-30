"""Private cycle two proposal and single reviewed worker operation."""

import argparse
import json
import os
from pathlib import Path
import runpy

from confirmation_training.binding import bind
from cycle_two.campaign import VERSION
from cycle_two.operator import execute
from cycle_two.review import prepare
from data import read

original = runpy.run_path(str(Path(__file__).with_name("icml2027-iterative-operation.py")))
operate = bind(original["operate"], VERSION=VERSION, execute=execute)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    actions = p.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("prepare", allow_abbrev=False)
    plan.add_argument("--commit", required=True)
    plan.add_argument("--steps", type=int, required=True)
    plan.add_argument("--minutes", type=int, required=True)
    plan.add_argument("--extension", action="append", default=[])
    plan.add_argument("arms", nargs="+")
    op = actions.add_parser("worker", allow_abbrev=False)
    op.add_argument("--review", required=True)
    op.add_argument("--id", required=True)
    op.add_argument("--dispatch", action="store_true")
    op.add_argument("batch", type=Path)
    a = p.parse_args()
    private, pilot = a.private.resolve(), a.pilot.resolve()
    if a.action == "prepare":
        result = prepare(private, pilot, a.commit, a.arms, a.steps, a.minutes, a.extension)
    else:
        result = operate(private, pilot, read(a.batch), a.review, a.id, a.dispatch)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
