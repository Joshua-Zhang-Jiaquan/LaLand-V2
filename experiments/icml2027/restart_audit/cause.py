"""Link terminal job events to a private member-level balance snapshot."""

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path

from . import ARMS, HERE, check, digest, file_hash, job, read, summary

REPORT = "b4e107b156852cb788ef273f7a4d52b7e50e304defb62e9feffb0a6cd0842d72"
MESSAGE = "Job has been terminated due to insufficient cost"


def verify(archive, jobs):
    events = archive["events"]
    check(
        len(jobs) == len(events) == len({e["object_id"] for e in events}) == 4
        and {e["object_id"] for e in events} == {j["job_id"] for j in jobs}
        and archive["total"] == archive["count"] >= 4,
        "missing or duplicated terminal events",
    )
    by_task = {e["object_id"]: e for e in events}
    delays = []
    start = set()
    for arm, j in zip(ARMS, jobs, strict=True):
        job(j, arm)
        e = by_task[j["job_id"]]
        check(
            j["project_id"] == archive["public"]
            and e["object_type"] == "job"
            and e["reason"] == "JobStopping"
            and e["message"] == MESSAGE
            and e["first_timestamp"] == e["last_timestamp"]
            and int(j["timeline"]["run"]) < int(e["last_timestamp"])
            <= int(j["finished_at"]),
            "unrelated event or time",
        )
        start.add(int(e["last_timestamp"]))
        delays.append((int(j["finished_at"]) - int(e["last_timestamp"])) / 1000)
    check(len(start) == 1 and len(set(delays)) == 1, "asynchronous events")
    when = datetime.fromtimestamp(next(iter(start)) / 1000, timezone.utc)
    captured = datetime.fromisoformat(archive["time"])
    check(
        captured.tzinfo is not None
        and delays[0] <= (captured - when).total_seconds() <= 3600,
        "unrelated balance snapshot",
    )
    balances = archive["balances"]
    a, b = archive["public"], archive["alternative"]
    check(a != b and set(balances) == {a, b}, "ambiguous project mapping")
    amounts = [
        Decimal(balances[k][field])
        for k in (a, b)
        for field in ("member_remain_budget", "remain_budget")
    ]
    check(all(v.is_finite() for v in amounts), "missing or invalid credit units")
    return dict(
        events=len(events),
        cause="insufficient_cost",
        event_time=when.isoformat(),
        terminal_delay_seconds=delays[0],
        observed=archive["time"],
        original_member_negative=amounts[0] < 0,
        original_project_positive=amounts[1] > 0,
        alternative_member_positive=amounts[2] > 0,
        alternative_project_positive=amounts[3] > 0,
    )


def explain(private, projection, pin):
    check(summary(private) == read(HERE / "stopped.json", REPORT), "changed stop archive")
    jobs = [
        read(private / ("iterative-v4-" + k.lower() + "-s42") / "scheduler.json")
        for k in ARMS
    ]
    findings = verify(read(projection, pin), jobs)
    return dict(
        version="four-reader-stop-cause-v1",
        report=REPORT,
        binding=digest([pin, file_hash(Path(__file__))]),
        **findings,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("private", "projection"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pin", required=True)
    print(json.dumps(explain(**vars(p.parse_args())), sort_keys=True, indent=2))
