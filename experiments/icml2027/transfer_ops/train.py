"""Grant-bound rank entry point. No dispatch, discovery or admission fallback."""

import argparse
import os
from pathlib import Path

from confirmation_training import gates, launcher, worker
from confirmation_training.binding import bind
from data import check
from long_training import contract as c
from ops import controller as ops
from transfer_qualify import worker as hardware_check
from transfer_training import receipts

from . import protocol as p, store
from .campaign import registered
from .mission import teacher_path


class TransferWorker(worker.Worker):
    # Preserve DDP, optimizer, physical schedule, evidence and checkpoint writers.
    admit = bind(worker.Worker.admit, admission=receipts)


launch = bind(launcher.run, Worker=TransferWorker)


def rank(private, pilot, work, approval, pin):
    expected = os.environ.get("TRANSFER_MANIFEST_SHA256")
    path = p.owner(work / "manifest.json")
    check(c.is_hash(expected) and ops.digest(path) == expected, "rank launch not admitted")
    m = ops.read(path)
    template = ops.read(pilot / "request-003.json")
    a = p.designation(p.pinned(private, approval), approval, m["commit"], m["release"], template)
    op = p.operation(p.pinned(private, pin), pin, approval, a)
    check(
        op["kind"] == p.TRAIN
        and pin == m["operation"]
        and m["approval"] == approval
        and m["name"] == op["run"] + "/" + work.name
        and work == private / "ledger" / op["run"] / work.name
        and not (work / "exit").exists()
        and not (private / "pause").exists()
        and (pilot.parent / "hl-next16/hold").is_file(),
        "different transfer operation",
    )
    arm = registered(private, a).run(op["run"])
    root = store.pair_root(private, approval, a, pilot=pilot, src=ops.REPO)
    paths = gates.layout(root, arm)
    grant = p.pinned(private, op["permit"])
    hardware_check.hardware(hardware_check.environment(os.environ))
    launch(paths, arm, grant, op["permit"], pilot, teacher_path(private, arm))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for flag in ("private", "pilot", "work"):
        cli.add_argument("--" + flag, required=True, type=Path)
    cli.add_argument("--authorization", dest="approval", required=True)
    cli.add_argument("--operation", dest="pin", required=True)
    rank(**vars(cli.parse_args()))
