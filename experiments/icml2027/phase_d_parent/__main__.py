"""Prepare a lock proposal or replay previously authenticated private records offline."""

import argparse
import json
import os
from pathlib import Path

from data import check
from evaluation.long_context import digest
from finalist_dev.records import _json
from long_training import contract as c

from . import replay, roster


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = p.add_subparsers(dest="action", required=True)
    for action in ("prepare", "verify", "admission", "parent", "crossing"):
        sub = commands.add_parser(action, allow_abbrev=False)
        sub.add_argument("--packet", type=Path, required=True)
        sub.add_argument("--registered", required=True)
        sub.add_argument("--expected", required=True)
        if action == "prepare":
            sub.add_argument("--out", type=Path, required=True)
        else:
            sub.add_argument("--lock", type=Path, required=True)
            sub.add_argument("--approved", required=True)
        if action in ("admission", "crossing"):
            sub.add_argument("--witness", type=Path, required=True)
            sub.add_argument("--observation", required=True)
        if action in ("parent", "admission", "crossing"):
            sub.add_argument("--parent16", type=Path, required=True)
        if action == "parent":
            sub.add_argument("--id", required=True)
            sub.add_argument("--checkpoint-sha256", required=True)
        if action == "crossing":
            sub.add_argument("--parent65", type=Path)
            sub.add_argument("--staged", type=Path)
    args = p.parse_args()
    packet = _json(args.packet.read_bytes())
    params = dict(registered=args.registered, expected=args.expected)
    if args.action == "prepare":
        check("locks" not in args.out.resolve().parts, "only an external proposal is allowed")
        value = roster.proposed(packet, **params)
        with args.out.open("xb") as f:
            f.write(c.canonical(value))
        pin = digest(value)
        check(c.checked_plan(args.out, pin) == value, "proposal readback")
        result = dict(proposal_sha256=pin, review_required=True)
    else:
        lock = roster.verify(
            packet, c.checked_plan(args.lock, args.approved), approved=args.approved, **params
        )
        releases = packet["releases"]
        if args.action == "verify":
            result = dict(
                verified=True,
                lock_sha256=args.approved,
                resource_envelope=lock["resource_envelope"],
            )
        elif args.action == "parent":
            roster.spec_for(lock, args.id)
            result = replay.parent(
                lock, releases, args.id, args.parent16.resolve() / args.id, args.checkpoint_sha256
            )
        else:
            witness = _json(args.witness.read_bytes())
            if args.action == "admission":
                result = replay.admission(
                    lock,
                    releases,
                    witness,
                    expected=args.observation,
                    results=args.parent16.resolve(),
                )
            else:
                roots = {
                    k: getattr(args, k).resolve()
                    for k in ("parent16", "parent65", "staged")
                    if getattr(args, k) is not None
                }
                result = replay.crossing(
                    lock, releases, witness, expected=args.observation, roots=roots
                )
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
