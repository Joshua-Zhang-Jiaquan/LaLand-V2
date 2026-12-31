"""Observe a recovered wave and optionally advance its verified survivors.

Use with the original worker checkout on PYTHONPATH. Without --advance-through
this can only reconcile and review existing allocations. Never starts recovery.
"""

import argparse
import fcntl
import os
from pathlib import Path
import runpy

from confirmation_training.binding import bind
from cycle_four import campaign, operator
from data import read
from evaluation.long_context import digest
from ops import controller as ops

scripts = Path(__file__).resolve().parent
host = runpy.run_path(str(scripts / "icml2027-cycle-four-follow.py"))
fund = runpy.run_path(str(scripts / "icml2027-cycle-four-funding.py"))
require = campaign.require


def predecessor(private, project):
    """Do not extend a partially submitted or redirected wave."""
    pin = host["review"]["RECOVERY"]
    ticket = read(private / "locks" / campaign.VERSION / (pin + ".json"))
    require(
        digest(ticket) == pin and ticket["billing"] == fund["project_pin"](project),
        "wrong recovery ticket",
    )
    for arm in campaign.ROSTER:
        rid = campaign.design(arm)["id"]
        work = private / "ledger" / rid / "005"
        require(
            read(work / "manifest.json")["iterative_review"] == pin
            and read(work / "request.json")["project_id"] == project
            and read(work / "receipt.json")["job_id"],
            "incomplete recovery wave",
        )


class Continuation(operator.Controller):
    """Validate the original pilot before adapting the in-memory request copy."""

    def __init__(self, project):
        self.project = project

    def validate_template(self, template, parent):
        ops.validate_template(template, parent)
        fund["funding"](template, self.project)
        # The pinned operator loads this dict from disk anew under dispatch.lock.
        template["project_id"] = self.project


def supervisor(project):
    billing = fund["project_pin"](project)

    def capacity(private, template, pilot):
        original = read(pilot / "request-003.json")
        require(
            template == dict(original, project_id=project), "unexpected template change"
        )
        return fund["capacity"](private, original, pilot)

    delegate = bind(operator.execute, ops=Continuation(project), capacity=capacity)

    def execute(private, pilot, pin, config, minutes, *, dispatch=False):
        ticket = read(private / "locks" / campaign.VERSION / (pin + ".json"))
        require(
            digest(ticket) == pin
            and ticket["billing"] == billing
            and int(ticket["attempts"][config["id"]]) >= 6,
            "unapproved continuation",
        )
        predecessor(private, project)
        return delegate(private, pilot, pin, config, minutes, dispatch=dispatch)

    def prepare(*args):
        batch = host["review"]["prepare"](*args)
        batch["ticket"]["billing"] = billing
        batch["review"] = digest(batch["ticket"])
        return batch

    api = host["api"].copy()
    reconcile = bind(api["reconcile"], capacity=fund["capacity"])
    api["monitor"] = bind(api["monitor"], reconcile=reconcile)
    api["proposal"] = bind(api["proposal"], prepare=prepare, execute=execute)
    api["submit"] = bind(api["submit"], execute=execute)
    observe = bind(host["observe"], api=api)
    return bind(host["supervise"], api=api, observe=observe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--project", required=True)
    stops = [s for s in campaign.STOPS if s >= 10882]
    p.add_argument("--from-steps", type=int, choices=stops, default=10882)
    p.add_argument("--advance-through", type=int, choices=stops)
    args = p.parse_args()
    os.umask(0o077)
    private, pilot = args.private.resolve(strict=True), args.pilot.resolve(strict=True)
    with (private / "cycle-four-follow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        predecessor(private, args.project)
        supervisor(args.project)(private, pilot, args.from_steps, args.advance_through)


if __name__ == "__main__":
    main()
