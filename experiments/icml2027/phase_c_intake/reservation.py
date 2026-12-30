"""Check the campaign ledger against both views of scheduler commitments."""

import math
import re

from data import check
from dispatch_guard import admission as guard
from ops import controller as ops
from . import review as r

PREFIX = "laland-v2-ic27-"


def integer(value, *, minimum=0):
    return type(value) in (str, int) and str(value).isdecimal() and int(value) >= minimum


def charge(job):
    raw = job.get("running_time_ms")
    if job["status"] in guard.TERMINAL:
        check(integer(raw), "missing terminal charge")
        check(job["status"] != "job_succeeded" or int(raw) > 0, "empty successful charge")
    else:
        check(
            integer(raw) or (raw is None and job["status"] != "job_running"),
            "invalid live duration",
        )
    return ops.hours(job)


def shape(req):
    cfg = req["framework_config"]
    check(
        type(cfg) is list
        and len(cfg) == 1
        and type(cfg[0]["instance_count"]) is int
        and cfg[0]["instance_count"] == 1
        and req["project_id"] == ops.PROJECT
        and req["logic_compute_group_id"] == ops.GROUP
        and str(req["task_priority"]) == "4",
        "unexpected allocation shape",
    )


def catalog(private, template, pilot):
    """Bind every billed attempt, including other arms. Reject a missing request."""
    shape(template)
    entries = {}

    def remember(jid, key, phase, request):
        check(type(jid) is str and jid and jid not in entries, "ambiguous scheduler receipt")
        entries[jid] = (key, phase, request)

    for receipt in sorted(pilot.glob("receipt-*.json")):
        remember(r.load(receipt)["Result"]["job_id"], receipt.stem, "diagnose", None)
    root = private / "ledger"
    for run in sorted(root.iterdir()):
        check(run.is_dir() and run.resolve() == run, "invalid ledger root")
        index = 0
        for folder in sorted(run.iterdir()):
            if folder.name == "worker.lock":
                r.file(folder)
                continue
            index += 1
            check(
                folder.is_dir() and folder.resolve() == folder and folder.name == f"{index:03d}",
                "invalid or missing attempt",
            )
            key = f"{run.name}/{folder.name}"
            req = r.load(folder / "request.json")
            m = r.load(folder / "manifest.json")
            spec = r.load(folder / "spec.json")
            jid = r.load(folder / "receipt.json")["job_id"]
            shape(req)
            check(
                m["name"] == key
                and spec["id"] == run.name
                and re.fullmatch("[a-z0-9][a-z0-9-]+", run.name)
                and m["phase"] == spec["phase"] in ops.PHASE_HOURS
                and m["spec"] == ops.digest(folder / "spec.json")
                and req["name"] == PREFIX + run.name + "-" + folder.name
                and type(spec["minutes"]) is int
                and spec["minutes"] > 0
                and integer(req["max_running_time_ms"], minimum=1)
                and int(req["max_running_time_ms"]) == spec["minutes"] * 60000,
                "incorrect campaign identity, phase or reservation",
            )
            remember(jid, key, m["phase"], req)
    return entries


def reconcile(snapshot, entries, jobs):
    """Check the final merged inventory, including peers missing from the filtered list."""
    known = set()
    held = {p: 0 for p in ops.PHASE_HOURS}
    for jid, (key, phase, request) in entries.items():
        job = jobs[jid]
        state = snapshot["states"][key]
        check(
            job["job_id"] == state["id"] == jid and state["status"] == job["status"],
            "inconsistent receipt inventory",
        )
        known.add(key)
        amount = int(job.get("running_time_ms") or 0)
        if job["status"] in guard.ACTIVE:
            check(
                guard.committed(job) and integer(job["gpu_count"]) and int(job["gpu_count"]) == 8,
                "unaccounted campaign allocation",
            )
            if request is None:
                limit = job.get("max_running_time_ms")
                check(integer(limit, minimum=1), "missing active pilot reservation")
                snapshot["charged_and_reserved"]["diagnose"] += (
                    8 * max(0, int(limit) - amount) / 3600000
                )
            else:
                check(job["name"] == request["name"], "changed active attempt")
                limit = request["max_running_time_ms"]
            amount = max(amount, int(limit))
        held[phase] += 8 * amount
    check(set(snapshot["states"]) == known, "ledger changed during admission")
    for jid, job in jobs.items():
        if guard.committed(job) and job["name"].startswith(PREFIX):
            check(
                jid in entries
                and entries[jid][2] is not None
                and job["name"] == entries[jid][2]["name"],
                "untracked active campaign job",
            )
    funds = snapshot["charged_and_reserved"]
    check(
        set(funds) == set(held)
        and all(
            math.isfinite(x)
            and 0 <= x <= ops.PHASE_HOURS[k]
            and math.isclose(held[k] / 3600000, x, rel_tol=0, abs_tol=1e-9)
            for k, x in funds.items()
        ),
        "inconsistent or exceeded phase budget",
    )
    return snapshot
