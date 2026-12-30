"""Review a private batch or operate on one approved development worker."""

import argparse
import json
import os
from pathlib import Path

from data import read
from evaluation.long_context import digest, is_hash
from iterative.campaign import VERSION, design, require
from iterative.operator import execute
from iterative.review import prepare
from ops.controller import save


def proposal(private, request):
    jobs = request["jobs"]
    require(1 <= len(jobs) <= 4, "review one wave of workers")
    layouts = request["layouts"]
    configs = [
        (design(j["arm"], j["steps"], j.get("repair"), len(layouts)), j["minutes"]) for j in jobs
    ]
    ticket = prepare(
        private,
        request["commit"],
        request["release"],
        request["packet"],
        request["packet_pin"],
        request["operation"],
        layouts,
        request["extensions"],
        configs,
    )
    return dict(review=digest(ticket), ticket=ticket, configs={c["id"]: c for c, _ in configs})


def operate(private, pilot, batch, review, rid, dispatch):
    require(
        is_hash(review) and digest(batch["ticket"]) == batch["review"] == review, "wrong review"
    )
    ticket = batch["ticket"]
    config = batch["configs"][rid]
    require(config["id"] == rid and digest(config) == ticket["recipes"][rid], "wrong arm")
    folder = private / "locks" / VERSION
    path = folder / (review + ".json")
    if not dispatch and not path.exists():
        folder.mkdir(exist_ok=True, mode=0o700)
        save(path, ticket, True)
    require(read(path) == ticket, "review changed")
    return execute(private, pilot, review, config, ticket["minutes"][rid], dispatch=dispatch)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--private", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("prepare", allow_abbrev=False)
    plan.add_argument("request", type=Path)
    op = sub.add_parser("worker", allow_abbrev=False)
    op.add_argument("--pilot", type=Path, required=True)
    op.add_argument("--review", required=True)
    op.add_argument("--id", required=True)
    op.add_argument("--dispatch", action="store_true")
    op.add_argument("batch", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        result = proposal(args.private.resolve(), read(args.request))
    else:
        result = operate(
            args.private.resolve(),
            args.pilot.resolve(),
            read(args.batch),
            args.review,
            args.id,
            args.dispatch,
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
