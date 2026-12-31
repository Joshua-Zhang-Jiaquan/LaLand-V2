"""One bounded recovery of the four budget-stopped workers from step 9728.

Default to read-only checks. Dispatch requires an explicit billing project and
the reviewed ticket hash. Never retry or overwrite an attempt.
"""

import argparse
import fcntl
import os
from pathlib import Path
import runpy
import time

from cycle_four import campaign as c, operator, train
from data import read, sha
from dispatch_guard import admission
from evaluation.long_context import digest
from ops import controller as ops

scripts = Path(__file__).resolve().parent


def script(name):
    return runpy.run_path(str(scripts / ("icml2027-cycle-four-" + name + ".py")))


resume = script("resume")
fund = script("funding")
host = script("follow")
PIN = host["PIN"]
MINUTES = 480
EXPECTED = "4195f05b9f1a502884d38208d528eb34053f214526de169ef7c74124512c83a9"
require = c.require


def review(private, pilot, project):
    batch = resume["prepare"](private, pilot, MINUTES)
    ticket = batch["ticket"]
    require(batch["review"] == digest(ticket) == EXPECTED, "changed recovery inputs")
    ticket["billing"] = fund["project_pin"](project)
    ticket["stop_reason"] = fund["CAUSE"]
    batch["review"] = digest(ticket)
    require(batch["review"] == host["review"]["RECOVERY"], "unknown funding ticket")
    return batch


def boundary(private, pilot, cfg, ticket):
    rid = cfg["id"]
    work = private / "ledger" / rid
    out = operator.shared(pilot) / "results" / rid
    require(
        cfg == c.design(cfg["arm"], resume["STOP"])
        and ticket["recipes"][rid] == digest(cfg)
        and ticket["minutes"][rid] == MINUTES
        and ticket["attempts"][rid] == "005"
        and ticket["recovery"][rid] == resume["EVIDENCE"][cfg["arm"]]
        and ticket["cursors"][rid] == digest(read(out / "latest.json"))
        and sorted(p.parent.name for p in work.glob("*/request.json"))
        == ["001", "002", "003", "004"]
        and not (work / "005").exists()
        and not (operator.shared(pilot) / "ledger" / rid / "005").exists()
        and (pilot.parent / "hl-next16/hold").is_file(),
        "unreviewed or duplicate attempt",
    )
    spec = operator.spec_for(cfg, MINUTES)
    operator.inventory(private, spec)
    train.preflight(c.Recipe(**cfg), private / "results", ticket)
    return spec


def request(template, project, spec, cmd):
    require(fund["project_pin"](project) == fund["ALTERNATIVE"], "wrong project")
    rid = c.validate(spec)
    req = dict(
        template,
        project_id=project,
        name=f"laland-v2-ic27-{rid}-005",
        description="LaLand-V2 development screen " + rid,
        command=cmd,
        max_running_time_ms=str(MINUTES * 60000),
    )
    fund["shape"](req)
    return req


def submit(private, pilot, project, template, spec, batch, source, before):
    ticket, pin = batch["ticket"], batch["review"]
    rid = spec["id"]
    path = private / "locks" / c.VERSION / (pin + ".json")
    require(
        digest(read(path)) == pin == digest(ticket)
        and ticket["billing"] == fund["project_pin"](project)
        and ticket["release"] == sha(source / "files.sha256")
        and (source / "experiments/icml2027/cycle_four/train.py").is_file(),
        "changed training release or review",
    )
    work = private / "ledger" / rid / "005"
    inputs = ops.check_inputs(private, pilot, spec)
    work.mkdir(mode=0o700, exist_ok=False)
    ops.save(work / "spec.json", spec, True)
    ops.save(work / "config.json", spec["config"], True)
    manifest = dict(
        name=rid + "/005",
        commit=PIN,
        release=ticket["release"],
        spec=sha(work / "spec.json"),
        inputs=inputs,
        phase=spec["phase"],
        created=int(time.time()),
        before=before,
        iterative_review=pin,
    )
    ops.save(work / "manifest.json", manifest, True)
    cmd = operator.command(
        [
            "bash",
            str(source / "experiments/icml2027/ops/worker.sh"),
            str(work),
            str(private),
            str(pilot),
            sha(work / "manifest.json"),
        ]
    )
    req = request(template, project, spec, cmd)
    host["check"](private, pilot)
    c.check_calendar(MINUTES)
    ops.save(work / "request.json", req, True)
    receipt = ops.q("CreateJob", work / "request.json")
    ops.save(work / "receipt.json", receipt, True)
    job = ops.q("GetJob", dict(job_id=receipt["job_id"]))
    ops.verify(job, req)
    host["emit"](
        "submitted", arm=spec["config"]["arm"], before=before, status=job["status"]
    )
    require(job["status"] in admission.ACTIVE, "unexpected scheduler state")


def recover(private, pilot, project, approval=None):
    require(
        all(
            p.is_dir() and p.resolve() == p and not p.is_relative_to(ops.REPO)
            for p in (private, pilot)
        ),
        "private roots required",
    )
    with (private / "dispatch.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        host["check"](private, pilot)
        batch = review(private, pilot, project)
        template = read(pilot / "request-003.json")
        parent = ops.q(
            "GetJob", dict(job_id=read(pilot / "receipt-003.json")["Result"]["job_id"])
        )
        ops.validate_template(template, parent)
        fund["stopped"](private)
        fund["funding"](template, project)
        ticket, pin = batch["ticket"], batch["review"]
        require(approval is None or approval == pin, "different approval")
        specs = [
            boundary(private, pilot, cfg, ticket) for cfg in batch["configs"].values()
        ]
        require([s["config"]["arm"] for s in specs] == list(c.ROSTER), "changed roster")
        with admission.installed(private, persist=approval is not None):

            def current(n):
                state = fund["capacity"](private, template, pilot)
                fund["room"](state, n, "screen", MINUTES)
                return state

            initial = current(len(specs))
            for spec in specs:
                ops.eligible(initial, spec)
                request(template, project, spec, "preview")
            host["emit"](
                "reviewed",
                review=pin,
                committed=initial["committed"],
                charged_and_reserved=initial["charged_and_reserved"],
                reserved_hours=8 * len(specs) * MINUTES / 60,
                steps=resume["STOP"],
            )
            if approval is None:
                return
            source = ops.freeze(private, PIN)
            path = private / "locks" / c.VERSION / (pin + ".json")
            ops.save(path, ticket, True)
            for i, spec in enumerate(specs):
                host["check"](private, pilot)
                fund["funding"](template, project)
                cfg = spec["config"]
                require(
                    resume["archived"](private, pilot, cfg["arm"])["evidence"]
                    == ticket["recovery"][spec["id"]]
                    and boundary(private, pilot, cfg, ticket) == spec,
                    "changed checkpoint",
                )
                state = current(len(specs) - i)
                ops.eligible(state, spec)
                submit(
                    private,
                    pilot,
                    project,
                    template,
                    spec,
                    batch,
                    source,
                    state["committed"],
                )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--dispatch-reviewed", metavar="TICKET_HASH")
    args = parser.parse_args()
    recover(
        args.private.resolve(),
        args.pilot.resolve(),
        args.project,
        args.dispatch_reviewed,
    )
