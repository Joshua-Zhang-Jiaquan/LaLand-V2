"""Prepare, measure or independently replay the post-65K development check."""

import argparse
import json
import os
from pathlib import Path

from . import contract as t, worker, verify


def prepare(args):
    destination = worker.separate(args.plan, args.parent, args.child)
    ctx = t.inspect(args.parent, args.child, **{k: getattr(args, k) for k in t.PINS})
    pin = verify.save_new(destination, ctx.plan)
    print(json.dumps(dict(plan_sha256=pin, span=t.WIDTH, approval_required=True)))


def readback(args):
    result = verify.replay(
        args.parent,
        args.child,
        args.out,
        expected_sha256=args.complete_sha256,
        checkpoint_sha256=args.checkpoint_sha256,
    )
    print(
        json.dumps(
            dict(
                verified=True,
                passed=result["passed"],
                review_required=True,
                evaluation_gpu_hours=result["evaluation_gpu_hours"],
            )
        )
    )


def main(argv=None):
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = cli.add_subparsers(required=True)
    for mode, fn in (("prepare", prepare), ("run", worker.run), ("verify", readback)):
        cmd = modes.add_parser(mode, allow_abbrev=False)
        cmd.set_defaults(fn=fn)
        for key in (
            "parent",
            "child",
            *(("plan",) if mode != "verify" else ()),
            *(("out",) if mode != "prepare" else ()),
        ):
            cmd.add_argument("--" + key, required=True, type=Path)
        if mode == "prepare":
            for key in t.PINS:
                cmd.add_argument("--" + key.replace("_", "-"), required=True)
        elif mode == "run":
            cmd.add_argument("--data", type=Path, required=True)
            cmd.add_argument("--plan-sha256", required=True)
        else:
            cmd.add_argument("--complete-sha256", required=True)
            cmd.add_argument("--checkpoint-sha256", required=True)
    args = cli.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
