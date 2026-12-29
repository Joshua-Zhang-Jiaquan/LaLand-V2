"""Prepare, run or replay one explicitly authorized post-65K training stage."""

import argparse
import json
import os
from pathlib import Path

from data import check, read
from long_training import contract as c
from . import contract as ct, evidence as ev, worker


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = p.add_subparsers(dest="op", required=True)
    for op in ("prepare", "verify", "run"):
        sub = commands.add_parser(op, allow_abbrev=False)
        for name in ("parent16", "parent65", "preflight", "out", "plan"):
            sub.add_argument("--" + name, type=Path, required=True)
        if op == "prepare":
            sub.add_argument("--width", choices=ct.WIDTHS, type=int, required=True)
            for name in ("release", "checkpoint", "clearance"):
                sub.add_argument(f"--{name}-sha256", required=True)
        else:
            sub.add_argument("--plan-sha256", required=True)
        if op == "run":
            sub.add_argument("--until", type=int, required=True)
            sub.add_argument("--data", type=Path, required=True)
            sub.add_argument("--teacher", type=Path)
            sub.add_argument("--qualification-sha256")
        if op == "verify":
            sub.add_argument("--kind", choices=("profile", "boundary"), required=True)
            sub.add_argument("--qualification-sha256", required=True)
            sub.add_argument("--boundary-sha256")
    return p


def main():
    os.umask(0o077)
    args = parser().parse_args()
    paths = ct.Layout(
        *(p.resolve() for p in (args.parent16, args.parent65, args.preflight, args.out))
    )
    paths.protect(new_plan=args.plan if args.op == "prepare" else None)
    if args.op == "prepare":
        plan = ev.prepare(
            paths, args.width, args.checkpoint_sha256, args.clearance_sha256, args.release_sha256
        )
        with args.plan.open("xb") as f:
            f.write(c.canonical(plan))
        pin = c.digest(plan)
        check(c.checked_plan(args.plan, pin) == plan, "plan readback")
        result = dict(
            plan_sha256=pin,
            width=args.width,
            profile_stop=plan["profile_stop"],
            last=plan["last"],
            positions=plan["positions"],
            requires_external_review=True,
        )
    else:
        plan = c.checked_plan(args.plan, args.plan_sha256)
        if args.op == "run":
            worker.run(args, paths, plan)
            return
        chain = ev.rebuild(paths, plan)
        s = ct.Stage(plan["width"])
        if args.kind == "profile":
            check(args.boundary_sha256 is None, "unexpected boundary digest")
            result = ev.verify_profile(paths.out, chain.recipe, plan, args.qualification_sha256)
        else:
            result = chain.boundary(s, args.qualification_sha256)
            ev.check_receipt(paths.out / f"boundary-{s.width}.json", args.boundary_sha256, result)
        ct.verify_optimizer(paths.out, chain.recipe, result["step"])
        result = dict(
            receipt=result,
            current_ledger=ev.charged(
                paths.out, chain.origin, read(paths.out / "latest.json")["step"]
            ),
        )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
