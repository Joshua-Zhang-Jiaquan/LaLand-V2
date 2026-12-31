"""Repeat a failed 512-step delivery once from its intact 120-step checkpoint.

Load the original training package from the reviewed checkout. Only the host
controller and post-run accounting hooks are newer. Nothing in the failed
incoming directory is ever used to initialize, score or qualify a worker.
"""

from pathlib import Path
import runpy
from types import SimpleNamespace

from confirmation_training.binding import bind
from cycle_three import campaign, operator, transfer
from cycle_three.train import preflight
from data import read, sha
from evaluation.long_context import digest
from ops import controller
from ops.controller import require

scripts = Path(__file__).resolve().parent
original = runpy.run_path(str(scripts / "icml2027-cycle-three.py"))
checks = runpy.run_path(str(scripts / "icml2027-cycle-three-review.py"))
host = runpy.run_path(str(scripts.parent / "experiments/icml2027/ops/controller.py"))


def failed_delivery(last, spec):
    closed = read(last / "closed.json")
    resume = read(last / "transfer.json")["resume"]
    require(
        last.name == "002"
        and last.parent.name == spec["id"]
        and spec == read(last / "spec.json")
        and spec["phase"] == "screen"
        and spec["config"]["steps"] == 512
        and closed["status"] == "job_failed"
        and closed["job_id"] == read(last / "receipt.json")["job_id"]
        and int(closed["running_time_ms"]) > 0
        and resume["step"] == 120
        and (last / "incoming/exit").read_text().split()[0] == "0"
        and not (last / "exit").exists()
        and not (last / "transferred.json").exists(),
        "no failed screen delivery",
    )
    return dict(
        failed=sha(last / "closed.json"),
        previous=sha(last / "manifest.json"),
        restart=resume,
    )


def restart_boundary(last, run, spec):
    evidence = failed_delivery(last, spec)
    before = last.parent / "001"
    closed = read(before / "closed.json")
    inventory = read(before / "transferred.json")
    require(
        closed["status"] == "job_succeeded"
        and closed["job_id"] == read(before / "receipt.json")["job_id"]
        and read(before / "manifest.json")["commit"] == read(last / "manifest.json")["commit"]
        and read(run / "latest.json") == evidence["restart"]
        and (run / "status").read_text().strip() == "complete"
        and {p.name for p in run.iterdir()} == set(inventory) - transfer.LOGS,
        "missing original boundary",
    )
    for path in run.iterdir():
        require(path.resolve() == path and sha(path) == inventory[path.name], "changed checkpoint")
    return True


def recovery(private, pilot, arm):
    cfg = campaign.design(arm, 512)
    rid = cfg["id"]
    last = private / "ledger" / rid / "002"
    spec = read(last / "spec.json")
    pin = read(last / "manifest.json")["iterative_review"]
    old = read(private / "locks" / campaign.VERSION / (pin + ".json"))
    require(
        digest(old) == pin
        and old["attempts"][rid] == "002"
        and old["recipes"][rid] == digest(cfg)
        and spec == operator.spec_for(cfg, old["minutes"][rid])
        and old["cases"] == campaign.layout.commitment(pilot)
        and old["suffixes"] == campaign.layout.commitment(pilot, False)
        and not (last.parent / "003").exists(),
        "wrong original screen",
    )
    restart_boundary(last, private / "results" / rid, spec)
    ticket = dict(old, recovery=failed_delivery(last, spec))
    for key in ("recipes", "attempts", "minutes", "cursors", "profiles", "scores"):
        ticket[key] = {rid: old[key][rid]}
    ticket["attempts"][rid] = "003"
    preflight(campaign.Recipe(**cfg), private / "results", ticket)
    return dict(configs={rid: cfg}, ticket=ticket, review=digest(ticket))


def operate(private, pilot, batch, review, rid, dispatch):
    require(
        batch == recovery(private, pilot, batch["configs"][rid]["arm"]),
        "recovery changed",
    )
    require(
        "restart_boundary" in host,
        "historical retry requires the reviewed ab585fd7 controller checkout",
    )
    submit = bind(host["submit"], restart_boundary=restart_boundary)
    ops = SimpleNamespace(**dict(vars(controller), submit=submit))
    execute = bind(operator.execute, ops=ops)
    worker = bind(original["operate"], execute=execute)
    return worker(private, pilot, batch, review, rid, dispatch)


def allocation_verified(work, closed):
    if closed["status"] != "job_failed":
        return checks["prior"]["allocation_verified"](work, closed)
    spec = read(work / "spec.json")
    evidence = failed_delivery(work, spec)
    retry = work.parent / "003"
    pin = read(retry / "manifest.json")["iterative_review"]
    ticket = read(work.parents[2] / "locks" / campaign.VERSION / (pin + ".json"))
    return (
        digest(ticket) == pin
        and ticket["recovery"] == evidence
        and read(retry / "spec.json") == spec
        and read(retry / "closed.json")["status"] == "job_succeeded"
        and read(retry / "transfer.json")["resume"] == evidence["restart"]
        and read(retry / "transferred.json")["step-000512.pt"]
        == read(work.parents[2] / "results" / spec["id"] / "step-000512.json")["sha256"]
    )


charge = bind(checks["charge"], allocation_verified=allocation_verified)
review = bind(checks["review"], charge=charge)
