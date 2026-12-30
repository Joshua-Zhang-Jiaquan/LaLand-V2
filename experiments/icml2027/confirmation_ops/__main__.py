"""One explicit dry run, submission or post-exit inspection under the shared lease."""

import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import re

from data import check
from dispatch_guard import admission as guard
from long_training import contract as c
from ops import controller as ops

from . import cohort, ledger
from .mission import Mission, confined


def inspect(private, run, attempt, observer_pin):
    check(
        re.fullmatch(r"(?:dev131-)?c[0-9]{2}-[a-z0-9-]+-s4[234]", run)
        and re.fullmatch(r"[0-9]{3}", attempt),
        "wrong attempt name",
    )
    work = confined(private, "ledger", run, attempt)
    ledger.complete(work)
    m = ops.read(work / "manifest.json")
    task = Mission.load(private, m["approval"], m["operation"], m["commit"], m["release"])
    cohort.review(task, inspect=True)
    check(
        task.spec == ops.read(work / "spec.json")
        and task.spec["id"] == run
        and m["spec"] == ops.digest(work / "spec.json")
        and ledger.attempts(private, task.run.name)[-1][0] == work,
        "must inspect most recent operation",
    )
    result = task.inspect(observer_pin=observer_pin)
    reply = dict(
        outcome=result,
        operation=m["operation"],
        approval=m["approval"],
        job=ops.read(work / "receipt.json")["job_id"],
        manifest=ops.digest(work / "manifest.json"),
    )
    pin = c.digest(reply)
    path = work / "inspection.json"
    if not path.exists():
        with path.open("xb") as fp:
            fp.write(c.canonical(reply))
    check(c.checked_plan(path, pin) == reply, "changed inspection")
    return dict(inspection_sha256=pin, review_required=True, **result_without_review(result))


def result_without_review(result):
    return {k: v for k, v in result.items() if k != "review_required"}


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, required=True)
    modes = cli.add_subparsers(dest="action", required=True)
    stage = modes.add_parser("stage", allow_abbrev=False)
    stage.add_argument("--commit", required=True)
    for action in ("smoke", "operation"):
        cmd = modes.add_parser(action, allow_abbrev=False)
        cmd.add_argument("--commit", required=True)
        cmd.add_argument("--submit", action="store_true")
        if action == "operation":
            cmd.add_argument("--authorization", required=True)
            cmd.add_argument("--operation", required=True)
    replay = modes.add_parser("inspect", allow_abbrev=False)
    replay.add_argument("--run", required=True)
    replay.add_argument("--attempt", required=True)
    replay.add_argument("--observer-receipt")
    return cli


def main():
    os.umask(0o077)
    a = parser().parse_args()
    private, pilot = a.private.resolve(strict=True), a.pilot.resolve(strict=True)
    check(
        (private / "ledger").is_dir()
        and (private / "results").is_dir()
        and (private / "release").is_dir(),
        "need existing ledger",
    )
    dry = a.action in ("smoke", "operation") and not a.submit
    guarded = getattr(ops.list_mine, "_guarded", False)
    if dry:
        check(not guarded, "use python -m confirmation_ops for a read-only guarded preview")
    elif a.action != "stage":
        check(guarded, "use python -m dispatch_guard confirmation for submission or inspection")
    with (
        confined(private, "dispatch.lock").open("rb" if dry else "a") as lease,
        guard.installed(private, persist=False) if dry else nullcontext(),
    ):
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.action == "stage":
            ledger.safe(private, pilot)
            _, pin = ledger.release(private, a.commit, prepare=True, published=True)
            print(json.dumps(dict(release=pin, staged=True, dispatched=False)))
            return
        template = ops.read(pilot / "request-003.json")
        ref = ops.read(pilot / "receipt-003.json")["Result"]["job_id"]
        ops.validate_template(template, ops.q("GetJob", dict(job_id=ref)))
        if a.action == "inspect":
            ledger.account(private, template, pilot, dispatch=True)
            result = inspect(private, a.run, a.attempt, a.observer_receipt)
        else:
            result = ledger.submit(
                private,
                pilot,
                template,
                a.commit,
                authorization=getattr(a, "authorization", None),
                pin=getattr(a, "operation", None),
                dispatch=a.submit,
                lease=lease,
            )
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
