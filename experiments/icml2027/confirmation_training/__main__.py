"""Describe the registered schedule, prepare one permit, train or replay one operation."""

import argparse
import json
import os
from pathlib import Path

from data import check
from confirmation import stages
from finalist_dev.records import _json
from long_training import contract as c

from . import admission, gates, receipts, registration as reg


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="action", required=True)
    for op in ("describe", "propose", "verify", "prepare", "run", "inspect"):
        sub = commands.add_parser(op, allow_abbrev=False)
        if op == "describe":
            sub.add_argument("--release-sha256", required=True)
            continue
        sub.add_argument("--packet", required=True, type=Path)
        sub.add_argument("--registered", required=True)
        sub.add_argument("--expected", required=True)
        if op in ("propose", "prepare"):
            sub.add_argument("--out", type=Path, required=True)
        if op == "propose":
            continue
        sub.add_argument("--lock", type=Path, required=True)
        sub.add_argument("--approved", required=True)
        if op == "verify":
            continue
        sub.add_argument("--results", type=Path, required=True)
        sub.add_argument("--run-id", required=True)
        if op == "prepare":
            sub.add_argument("--width", type=int, choices=stages.CAPS, required=True)
            sub.add_argument("--until", type=int, required=True)
            sub.add_argument("--policy", type=json.loads)
            for key in ("checkpoint", "clearance", "qualification"):
                sub.add_argument(f"--{key}-sha256")
        if op in ("run", "inspect"):
            sub.add_argument("--grant", type=Path, required=True)
            sub.add_argument("--grant-sha256", required=True)
        if op == "run":
            sub.add_argument("--data", type=Path, required=True)
            sub.add_argument("--teacher", type=Path)
    return cli


def external(path, value):
    check("locks" not in path.resolve().parts, "propose outside operational locks")
    with path.open("xb") as f:
        f.write(c.canonical(value))
    pin = c.digest(value)
    check(c.checked_plan(path, pin) == value, "proposal readback")
    return pin


def command(a):
    if a.action == "describe":
        return reg.described(a.release_sha256)
    packet = _json(a.packet.read_bytes())
    if a.action == "propose":
        lock = reg.proposed(packet, registered=a.registered, expected=a.expected)
        return dict(lock_sha256=external(a.out, lock), review_required=True)
    lock = c.checked_plan(a.lock, a.approved)
    registration = reg.Registration(packet, lock, a.registered, a.expected, a.approved).verify()
    if a.action == "verify":
        return dict(verified=True, lock_sha256=a.approved, trainer=lock["trainer"])
    arm = registration.run(a.run_id)
    paths = gates.layout(a.results.resolve(), arm)
    if a.action == "prepare":
        check(not a.out.resolve().is_relative_to(a.results.resolve()), "external permit required")
        value, _ = admission.pack(
            paths,
            arm,
            a.width,
            a.until,
            checkpoint=a.checkpoint_sha256,
            clearance=a.clearance_sha256,
            qualification=a.qualification_sha256,
            policy=a.policy,
        )
        return dict(
            grant_sha256=external(a.out, value),
            run_id=arm.name,
            width=a.width,
            start=value["start"],
            until=a.until,
            review_required=True,
        )
    grant = c.checked_plan(a.grant, a.grant_sha256)
    if a.action == "run":
        from . import launcher

        return launcher.run(
            paths,
            arm,
            grant,
            a.grant_sha256,
            a.data.resolve(),
            a.teacher.resolve() if a.teacher else None,
        )
    return receipts.inspect(paths, arm, grant, a.grant_sha256)


def main():
    os.umask(0o077)
    result = command(parser().parse_args())
    if result is not None:
        print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
