"""Prepare, run or verify a frozen 65,536-position continuation."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

import torch
from data import check, read, sha
from training import train
from . import contract as c, evidence as ev, worker


def verify_optimizer(parent, recipe, step=c.BASE):
    """Use only metadata shapes and scalar counters from the verified CPU mapping."""
    path = parent / f"step-{step:06d}.pt"
    meta = read(path.with_suffix(".json"))
    check(meta.pop("sha256") == sha(path), "optimizer file changed")
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    check(ckpt["meta"] == meta, "frozen checkpoint sidecar mismatch")
    with torch.device("meta"):
        model = recipe.build()
    check(asdict(model.cfg) == meta["config"], "wrong model")
    c.optimizer_boundaries(
        ckpt, model, train.optimizer(model, True), recipe, step, c.TOKENS[step]
    )


def prepare(args):
    parent = args.parent.resolve()
    plan = c.parent_plan(parent, args.checkpoint_sha256, json.loads(args.policy))
    recipe = c.plan_recipe(parent, plan)
    ev.parent_evidence(parent, recipe)
    verify_optimizer(parent, recipe)
    check(not args.plan.resolve().is_relative_to(parent), "do not write into frozen parent")
    with args.plan.open("xb") as f:
        f.write(c.canonical(plan))
    print(
        json.dumps(
            dict(
                plan_sha256=sha(args.plan),
                policy=plan["execution"],
                first=c.FIRST,
                last=c.LAST,
                profile_stop=c.PROFILE,
            ),
            sort_keys=True,
        )
    )


def reviewed(parent, out, plan, approval):
    check(c.parent_plan(parent, plan["parent_sha256"], plan["policy"]) == plan, "parent changed")
    recipe = c.plan_recipe(parent, plan)
    ev.parent_evidence(parent, recipe)
    ev.verify_approval(out, recipe, plan, approval)
    verify_optimizer(out, recipe, c.PROFILE)
    return read(out / "profile-65536.json")


def verify(args):
    plan = c.checked_plan(args.plan, args.plan_sha256)
    profile = reviewed(args.parent, args.out, plan, args.qualification_sha256)
    print(
        json.dumps(
            dict(
                verified=True,
                qualification_sha256=args.qualification_sha256,
                profile=profile,
                promotion_131072=False,
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )


def compare(args):
    items = []
    for folder, approval in args.candidate:
        out = Path(folder)
        plan = read(out / "continuation.json")
        profile = reviewed(args.parent, out, plan, approval)
        release = read(out / f"step-{c.PROFILE:06d}.json")["release_sha256"]
        items.append((plan, release, profile))
    print(json.dumps(ev.compare_profiles(items), sort_keys=True, allow_nan=False))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="op", required=True)
    comb = commands.add_parser("compare", allow_abbrev=False)
    comb.add_argument("--parent", type=Path, required=True)
    comb.add_argument(
        "--candidate",
        nargs=2,
        metavar=("OUTPUT", "QUALIFICATION_SHA256"),
        action="append",
        required=True,
    )
    for name in ("prepare", "run", "verify"):
        cmd = commands.add_parser(name, allow_abbrev=False)
        cmd.add_argument("--parent", type=Path, required=True)
        cmd.add_argument("--plan", type=Path, required=True)
        if name == "prepare":
            cmd.add_argument("--checkpoint-sha256", required=True)
            cmd.add_argument("--policy", required=True, help="JSON execution policy")
        else:
            cmd.add_argument("--plan-sha256", required=True)
            cmd.add_argument("--out", type=Path, required=True)
            cmd.add_argument("--qualification-sha256", required=name == "verify")
        if name == "run":
            cmd.add_argument("--data", type=Path, required=True)
            cmd.add_argument("--until", type=int, default=c.PROFILE)
            cmd.add_argument("--teacher", type=Path)
    args = parser.parse_args()
    c.check_tree()
    {"prepare": prepare, "verify": verify, "run": worker.run, "compare": compare}[args.op](args)


if __name__ == "__main__":
    main()
