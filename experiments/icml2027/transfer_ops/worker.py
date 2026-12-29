"""Replay the same intake inside a frozen scheduler job. No scheduler APIs."""

import os
from pathlib import Path
import sys
import time

from confirmation_ops import ledger as shared
from confirmation_ops.worker import tokenizer
from confirmation_ops.mission import confined
from data import check
from long_training import contract as c
from ops import controller as ops

from . import campaign, journal, protocol as p
from .mission import Mission


def verify(work, private, pilot, expected):
    shared.safe(private, pilot)
    check(
        c.is_hash(expected)
        and ops.digest(journal.stored(work, "manifest.json")) == expected
        and not (work / "exit").exists(),
        "changed or duplicate scheduler attempt",
    )
    m = ops.read(work / "manifest.json")
    src, pin = campaign.release(private, m["commit"], worker=True)
    check(src == ops.REPO and pin == m["release"], "wrong worker release")
    ctx = campaign.Campaign.load(
        private,
        src,
        pin,
        ops.read(confined(pilot, "request-003.json", file=True)),
        m["approval"],
        pilot=pilot,
    )
    # A scheduler can start the worker before returning its own job ID to the controller.
    # The scheduler command pins the manifest and request. Inspection requires the receipt.
    op, _ = journal.attempt(ctx, pilot, work, submitted=False)
    task = Mission.load(ctx, pilot, m["operation"], ignore=work)
    check(task.work == work and task.op == op, "unexpected worker directory or operation")
    args = task.prepare()
    check(c.digest(args) == m["command_sha256"], "changed approved command")
    return args, op


def main():
    check(len(sys.argv) == 5, "worker bootstrap arguments")
    started = time.time()
    work, private, pilot = map(Path, sys.argv[1:4])
    expected = sys.argv[4]
    args, op = verify(work, private, pilot, expected)
    if op["kind"] != p.PROFILE:
        tokenizer(work, pilot)
    duration = op["minutes"] * 60
    stop = int(started) + duration - min(1800, max(300, duration // 10))
    check(stop > time.time(), "insufficient runtime after verification")
    os.environ["STOP_EPOCH"] = str(stop)
    os.environ["TRANSFER_MANIFEST_SHA256"] = expected
    shared.safe(private, pilot)
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
