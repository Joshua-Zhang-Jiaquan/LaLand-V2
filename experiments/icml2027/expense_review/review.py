"""Read-only reconciliation of cached development attempts. No live capacity decision."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def raw(path):
    require(path.is_file() and path.resolve() == path, "expected a regular canonical file")
    return path.read_bytes()


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(raw(path))


def integer(value):
    require(
        type(value) is int
        and value >= 0
        or type(value) is str
        and re.fullmatch(r"0|[1-9][0-9]*", value),
        "invalid count or duration",
    )
    return int(value)


def verify_request(req, receipt, manifest, spec, run, attempt):
    require(
        re.fullmatch("[a-z0-9][a-z0-9-]{1,36}", run)
        and re.fullmatch("[0-9]{3}", attempt)
        and manifest["name"] == run + "/" + attempt
        and req["name"] == "laland-v2-ic27-" + run + "-" + attempt
        and spec["id"] == run
        and spec["phase"] == manifest["phase"]
        and spec["phase"]
        in ("diagnose", "screen", "evaluate", "finalist", "confirmation", "transfer", "reserve"),
        "run binding",
    )
    require(
        all(
            req[k] and req[k] == receipt[k]
            for k in (
                "name",
                "command",
                "framework",
                "workspace_id",
                "project_id",
                "logic_compute_group_id",
            )
        )
        and req["framework"] == "pytorch"
        and req["task_priority"] == receipt["task_priority"] == 4
        and len(req["framework_config"]) == len(receipt["framework_config"]) == 1,
        "request identity",
    )
    allocation = receipt["framework_config"][0]
    gpu = allocation["resource_spec_price"]
    require(
        all(integer(i["instance_count"]) == 1 for i in (allocation, req["framework_config"][0]))
        and integer(allocation["gpu_count"]) == integer(gpu["gpu_count"]) == 8
        and gpu["logic_compute_group_id"] == req["logic_compute_group_id"]
        and gpu["gpu_type"] == "NVIDIA_H100_SXM_80G",
        "H100 reservation",
    )
    minutes = integer(spec["minutes"])
    require(
        0
        < minutes * 60000
        == integer(req["max_running_time_ms"])
        == integer(receipt["max_running_time_ms"]),
        "duration mismatch",
    )
    return minutes


def entry(private, path, seen):
    run, attempt = path.parent.name, path.name
    manifest = read(path / "manifest.json")
    source = manifest["commit"]
    require(
        re.fullmatch("[a-f0-9]{64}", source)
        and digest(raw(private / "release" / source / "files.sha256")) == manifest["release"],
        "release changed",
    )
    blob = raw(path / "spec.json")
    require(digest(blob) == manifest["spec"], "specification changed")
    request = read(path / "request.json")
    received = read(path / "receipt.json")
    minutes = verify_request(request, received, manifest, json.loads(blob), run, attempt)
    job = received["job_id"]
    require(isinstance(job, str) and job and job not in seen, "duplicate receipt")
    seen.add(job)
    closed = path / "closed.json"
    state = "unresolved"
    duration = None
    if closed.exists() or closed.is_symlink():
        record = read(closed)
        require(
            record["job_id"] == job
            and record["status"] in ("job_succeeded", "job_stopped", "job_failed", "job_abnormal"),
            "terminal identity",
        )
        state = record["status"]
        duration = integer(record["running_time_ms"])
    return dict(
        run=run,
        attempt=attempt,
        phase=manifest["phase"],
        status=state,
        running_ms=duration,
        requested_minutes=minutes,
        commit=source,
        release=manifest["release"],
        spec=manifest["spec"],
    )


def summarize(rows):
    require(
        rows and len({(x["run"], x["attempt"]) for x in rows}) == len(rows), "attempt inventory"
    )
    groups = {}
    for phase in sorted({x["phase"] for x in rows}):
        attempts = [x for x in rows if x["phase"] == phase]
        closed = [x for x in attempts if x["status"] != "unresolved"]
        require(
            all((x["status"] == "unresolved") == (x["running_ms"] is None) for x in attempts),
            "duration missing or premature",
        )
        gpu_ms = sum(integer(x["running_ms"]) * 8 for x in closed)
        groups[phase] = dict(
            closed=len(closed),
            states=dict(Counter(x["status"] for x in attempts)),
            gpu_ms=gpu_ms,
            h100_hours=gpu_ms / 3600000,
        )
    total = sum(x["gpu_ms"] for x in groups.values())
    return dict(
        phases=groups,
        h100_hours=total / 3600000,
        gpu_ms=total,
        closed=sum(x["closed"] for x in groups.values()),
        unresolved=sum(x["status"] == "unresolved" for x in rows),
    )


def screens(rows, public):
    matched = 0
    for run in sorted({x["run"] for x in rows if x["phase"] == "screen"}):
        group = [x for x in rows if x["run"] == run]
        end = group[-1]
        if end["status"] != "job_succeeded":
            continue
        folder = "objective" if run.startswith("obj-") else "screens"
        report = read(public / folder / (run + ".json"))
        record = report["receipt"]
        require(
            record["id"] == run
            and all(record[k] == end[k] for k in ("commit", "release", "spec"))
            and record["attempts"] == len(group)
            and report["step"] == 512
            and report["split"] == "development"
            and abs(
                record["scheduler_gpu_hours"]
                - sum(integer(x["running_ms"]) * 8 for x in group) / 3600000
            )
            < 1.0e-10,
            "published training bill does not match",
        )
        matched += 1
    return matched


def collect(private, pilot, public):
    with (private / "dispatch.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        seen = set()
        for path in sorted(pilot.glob("receipt-*.json")):
            job = read(path)["Result"]["job_id"]
            require(job and job not in seen, "duplicate pilot ID")
            seen.add(job)
        excluded = len(seen)
        require(excluded > 0, "no earlier pilot inventory")
        rows = [
            entry(private, path, seen)
            for path in sorted((private / "ledger").glob("*/*"))
            if path.is_dir()
        ]
        return dict(
            version="cached-attempts-v1",
            cards_per_attempt=8,
            priority=4,
            live=False,
            approved=False,
            excluded_pilot_receipts=excluded,
            attempts=rows,
            matched_screen_reports=screens(rows, public),
            **summarize(rows),
        )


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("private", "pilot", "reports"):
        cli.add_argument("--" + name, type=Path, required=True)
    a = cli.parse_args()
    x = collect(a.private, a.pilot, a.reports)
    print(json.dumps(x, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
