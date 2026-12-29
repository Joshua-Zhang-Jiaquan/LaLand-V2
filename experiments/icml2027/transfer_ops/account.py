"""Read-only reconciliation of the shared ledger plus pending reservations and peer jobs."""

import math

from confirmation_training.binding import bind
from confirmation_ops import ledger, mission
from confirmation_ops.mission import confined, smoke_id
from data import check
from dispatch_guard import admission as guard
from ops import controller as ops
from long_training import contract as c

from . import protocol as p


def duration(job):
    raw = job.get("running_time_ms")
    if raw is None:
        check(job["status"] not in ("job_succeeded", "job_running"), "missing actual run time")
        return 0
    check(type(raw) in (int, str) and str(raw).isdecimal(), "invalid scheduler bill")
    amount = int(raw)
    check(job["status"] != "job_succeeded" or amount > 0, "missing successful charge")
    return amount


def balance(row, minutes, *, include=True):
    """Validate both phase and total ceilings against full time held through timeout."""
    check(
        set(row) == {"committed", "charged_and_reserved"}
        and type(row["committed"]) is int
        and 0 <= row["committed"] <= ops.CAP == 32,
        "invalid card count",
    )
    charges = row["charged_and_reserved"]
    check(
        set(charges) == set(ops.PHASE_HOURS)
        and ops.PHASE_HOURS["transfer"] == 1600
        and sum(ops.PHASE_HOURS.values()) == 7500
        and all(
            type(v) in (int, float) and math.isfinite(v) and 0 <= v <= ops.PHASE_HOURS[k]
            for k, v in charges.items()
        ),
        "invalid or exceeded phase charge",
    )
    reservation = minutes * 8 / 60 if include else 0
    check(
        row["committed"] + (8 if include else 0) <= ops.CAP
        and charges["transfer"] + reservation <= 1600
        and math.fsum(charges.values()) + reservation <= 7500,
        "GPU, transfer or shared budget exhausted",
    )
    return reservation


def terminal(job):
    return {key: job.get(key) for key in ("job_id", "status", "running_time_ms")}


def full_node(job):
    kind = job["framework_config"][0]["instance_spec_price_info"]["gpu_info"]["gpu_type"]
    check(
        type(kind) is str and "H100" in kind and "MIG" not in kind.upper(),
        "full H100 devices required",
    )


def job_for(work):
    req = ops.read(confined(work, "request.json", file=True))
    jid = ops.read(confined(work, "receipt.json", file=True))["job_id"]
    job = ops.q("GetJob", dict(job_id=jid))
    ops.verify(job, req)
    full_node(job)
    check(
        job["job_id"] == jid
        and job["status"] in tuple(guard.ACTIVE) + ops.TERMINAL
        and duration(job) <= int(req["max_running_time_ms"]),
        "job identity or allocation mismatch",
    )
    path = confined(work, "closed.json")
    if path.exists():
        check(
            job["status"] in ops.TERMINAL and ops.read(path) == terminal(job),
            "scheduler disagrees with terminal record",
        )
    return job


def active(template):
    """Use every visible project in the workspace, including other groups and queued jobs."""
    jobs = {}
    target = None
    page = 1
    while True:
        result = ops.q(
            "ListJobs",
            dict(
                workspace_id=template["workspace_id"],
                scope="TASK_LIST_SCOPE_MINE",
                PageNumber=page,
                page_size=100,
                status_list=list(guard.ACTIVE),
            ),
        )
        count = result["total"]
        check(
            type(count) in (int, str) and str(count).isdecimal(),
            "invalid scheduler inventory size",
        )
        if target is None:
            target = int(count)
        entries = result["jobs"] or []
        check(
            int(count) == target and len(entries) == min(100, target - len(jobs)),
            "incomplete or changing scheduler inventory",
        )
        for j in entries:
            jid = j["job_id"]
            check(
                type(jid) is str
                and jid
                and jid not in jobs
                and j["status"] in guard.ACTIVE
                and type(j["gpu_count"]) is int
                and j["gpu_count"] >= 0,
                "incomplete active GPU inventory",
            )
            jobs[jid] = j
        if len(jobs) == target:
            break
        page += 1
    return jobs


def snapshot(private, template, pilot, release, *, persist=False):
    """Do not create receipts on a dry run. Unknown submissions require reconciliation."""
    identities = set()
    pilots = set()
    live = {}
    billed = 0
    hardware = smoke_id(release)
    found_smoke = False
    all_active = {}

    def listing(_):
        jobs = active(template)
        for jid, j in live.items():
            if j["status"] in guard.ACTIVE:
                jobs.setdefault(jid, j)
        guard.reconcile_commitments(private, jobs, persist=persist, lookup=ops.q)
        for jid, j in jobs.items():
            check(
                jid == j["job_id"] and j["status"] in (*guard.ACTIVE, *ops.TERMINAL),
                "unknown scheduler commitment",
            )
            if j["status"] in guard.ACTIVE:
                check(
                    type(j["gpu_count"]) is int and j["gpu_count"] >= 0,
                    "unresolved accelerator inventory",
                )
                all_active[jid] = j
        return dict(all_active)

    def settled(path):
        return ops.read(confined(path, "receipt.json", file=True))["job_id"]

    def unique(jid):
        check(type(jid) is str and jid and jid not in identities, "duplicate scheduler receipt")
        identities.add(jid)

    def charge(job):
        return duration(job) * 8 / p.HOUR

    def request(method, args):
        check(method == "GetJob", "read-only scheduler check required")
        jid = args["job_id"]
        if jid not in live:
            live[jid] = ops.q(method, args)
        check(live[jid]["job_id"] == jid, "scheduler returned another job")
        return live[jid]

    for item in sorted(pilot.glob("receipt-*.json")):
        jid = ops.read(item)["Result"]["job_id"]
        unique(jid)
        pilots.add(jid)
    for directory in sorted((private / "ledger").glob("*/*")):
        if directory.name == "worker.lock":
            continue
        check(directory.is_dir() and directory.resolve() == directory, "untracked job directory")
        jid = settled(directory)
        unique(jid)
        m = ops.read(confined(directory, "manifest.json", file=True))
        req = ops.read(confined(directory, "request.json", file=True))
        check(
            m["name"] == str(directory.relative_to(private / "ledger"))
            and m["phase"] in ops.PHASE_HOURS
            and str(req["max_running_time_ms"]).isdecimal()
            and int(req["max_running_time_ms"]) > 0,
            "inconsistent job manifest",
        )
        if m["phase"] == "transfer" or directory.parent.name == hardware:
            j = job_for(directory)
            live[jid] = j
            if directory.parent.name == hardware:
                expected = mission.smoke(release)
                src = confined(private, "release", m["commit"])
                out = confined(private, "results", hardware)
                args = mission.command(
                    ["confirmation_qualify", "run", "--out", out, "--release-sha256", release]
                )
                check(
                    not found_smoke
                    and m["phase"] == "diagnose"
                    and j["status"] == "job_succeeded"
                    and m["release"] == release
                    and directory.name == "001"
                    and m["sequence"] == 1
                    and m["operation"] is None
                    and m["approval"] is None
                    and m["spec"] == ops.digest(directory / "spec.json")
                    and ops.read(directory / "spec.json") == expected
                    and m["command_sha256"] == c.digest(args)
                    and req == ledger.request(template, src, directory, private, pilot, expected),
                    "wrong hardware proof",
                )
                found_smoke = True
            else:
                if j["status"] in ops.TERMINAL:
                    check(
                        j["status"] == "job_succeeded"
                        and all(
                            (directory / k).is_file()
                            for k in ("closed.json", "exit", "inspection.json")
                        ),
                        "unsettled transfer charge",
                    )
                billed += max(
                    duration(j),
                    int(req["max_running_time_ms"]) if j["status"] in guard.ACTIVE else 0,
                )
    check(found_smoke, "missing scheduler evidence for 8-H100 qualification")
    frozen = bind(
        ops.account,
        ACTIVE=tuple(guard.ACTIVE),
        committed=guard.committed,
        list_mine=listing,
        recover_receipt=lambda w, r: settled(w),
        q=request,
        save=lambda *a, **kw: None,
        hours=charge,
    )
    row = frozen(private, template, pilot)
    for jid, j in live.items():
        if j["status"] in guard.ACTIVE:
            if jid in pilots:
                limit = j["max_running_time_ms"]
                check(
                    j["gpu_count"] == 8
                    and type(limit) in (int, str)
                    and str(limit).isdecimal()
                    and int(limit) > 0,
                    "missing active pilot reservation",
                )
                row["charged_and_reserved"]["diagnose"] += (
                    max(0, int(limit) - duration(j)) * 8 / p.HOUR
                )
            check(
                jid not in all_active or j["gpu_count"] == all_active[jid]["gpu_count"],
                "inconsistent GPU inventory",
            )
            all_active[jid] = j
    for jid, j in all_active.items():
        check(
            not j["name"].startswith("laland-v2-ic27-") or jid in identities,
            "untracked campaign job",
        )
    row["committed"] = max(row["committed"], sum(j["gpu_count"] for j in all_active.values()))
    check(
        math.isclose(
            row["charged_and_reserved"]["transfer"], billed * 8 / p.HOUR, rel_tol=0, abs_tol=1e-8
        ),
        "unreconciled transfer charges",
    )
    return row


def admit(snapshot, spec):
    ops.eligible(snapshot, spec)
    check(
        not any(
            k.startswith(spec["id"] + "/") and v["status"] in guard.ACTIVE
            for k, v in snapshot["states"].items()
        ),
        "active or restarting transfer worker",
    )
    before = {name: snapshot[name] for name in ("committed", "charged_and_reserved")}
    reservation = balance(before, spec["minutes"])
    return dict(before=before, reserved_h100_hours=reservation)
