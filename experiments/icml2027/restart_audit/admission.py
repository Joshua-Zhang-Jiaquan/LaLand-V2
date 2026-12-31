"""Validate the recorded recovery queue against private receipts without scheduler access."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path

from . import ARMS, HERE, STEP, TOKENS, check, digest, file_hash, read
from .cause import REPORT, MESSAGE

CAPTURE = "96a1a36e8902f8d72f8f65dad99b473411da78b450dab40b43f995bbc7785fde"
REVIEW = "e4467e43a4960eb6cf7d988c314d1ed2507dbea0232e86558faf8a2861845c10"
RELEASE = "a83bfd5fa60e089a9cf93d0e2c6e603ce17e65c9bc1799eefdde99615ed420cd"
COMMIT = "b457a518c53ae94f348bb982093d28309fcd2ef0ed5f713af8e93ba999b1a92d"
PROJECT = "d138e8ed58cb65041558f2c714a587c35dbe06053ec686e9d5f4da554dde598f"
HOURS = dict(
    screen=900,
    diagnose=500,
    finalist=500,
    confirmation=2400,
    transfer=1600,
    evaluate=900,
    reserve=700,
)
STOP = 10882


def utc(s):
    return datetime.fromtimestamp(s, timezone.utc).isoformat()


def accounting(projection):
    (preview,) = projection["preview"]
    dispatched, *records = projection["dispatch"]
    check(
        preview == dispatched
        and preview["review"] == REVIEW
        and preview["event"] == "reviewed"
        and preview["committed"] == 0
        and preview["reserved_hours"] == 256
        and preview["steps"] == STOP,
        "different preview or existing commitments",
    )
    check(
        len(records) == 4
        and tuple(v["arm"] for v in records) == ARMS
        and all(
            (r["before"], r["status"], r["event"])
            == (8 * i, "job_queuing", "submitted")
            for i, r in enumerate(records)
        ),
        "partial or out-of-order wave",
    )
    paid = preview["charged_and_reserved"]
    check(
        paid.keys() == HOURS.keys()
        and sum(HOURS.values()) == 7500
        and all(
            isfinite(amount) and 0 <= amount <= HOURS[key]
            for key, amount in paid.items()
        ),
        "invalid phase ledger",
    )
    reserved = 8 * 4 * 8
    total = fsum(paid.values())
    check(
        paid["screen"] + reserved <= HOURS["screen"] and total + reserved <= 7500,
        "insufficient screen or campaign hours",
    )
    return dict(
        phase="screen",
        screen_limit=HOURS["screen"],
        campaign_limit=sum(HOURS.values()),
        before=paid,
        campaign_before=total,
        maximum_added=reserved,
        screen_after_reservation=paid["screen"] + reserved,
        campaign_after_reservation=total + reserved,
    )


def inventory(x):
    jobs = x["jobs"]
    listed = x["allocation"]
    check(
        set(jobs) == set(ARMS)
        and len(listed) == 4
        and len(set(v["job_id"] for v in jobs.values())) == 4
        and {v["id"] for v in listed} == {v["job_id"] for v in jobs.values()},
        "duplicate or missing commitment",
    )
    for j in jobs.values():
        check(
            j["status"] == "job_queuing"
            and j["device"] == "NVIDIA_H100_SXM_80G"
            and j["roles"] == j["instances"] == 1
            and int(j["gpu_count"]) == 8
            and str(j["priority_name"]) == "4"
            and int(j["max_running_time_ms"]) == 28_800_000
            and sha256(j["project_id"].encode()).hexdigest() == PROJECT,
            "wrong recovery resources",
        )
        check(
            any(
                v["id"] == j["job_id"]
                and v["cards"] == 8
                and v["status"] == j["status"]
                for v in listed
            ),
            "scheduler disagreement",
        )
    events = x["events"]
    check(
        {e["object_id"] for e in events} == {v["id"] for v in listed}
        and all(
            e["reason"] == "Unschedulable"
            and e["object_type"] == "job"
            and "Insufficient cpu" in e["message"]
            and int(e["first_timestamp"])
            <= int(e["last_timestamp"])
            <= x["observed"] * 1000 + 999
            for e in events
        ),
        "inconsistent queue events",
    )
    return dict(
        cards=sum(v["cards"] for v in listed),
        devices="H100 SXM 80GB",
        workers=4,
        status="queued",
        running_at_observation=0,
        priority=4,
        queue_events=len(events),
        insufficient_cpu_mentioned_on_all=True,
    )


def verify(ledger, projection):
    x = read(projection, CAPTURE)
    costs = accounting(x)
    resources = inventory(x)
    ticket = read(ledger / "locks" / "iterative-v4" / (REVIEW + ".json"))
    check(
        digest(ticket) == REVIEW
        and ticket["commit"] == COMMIT
        and ticket["release"] == RELEASE
        and ticket["minimum_hours"] == 500
        and ticket["target_positions"] == 10_000_000_000
        and ticket["stop_reason"] == MESSAGE
        and ticket["billing"] == PROJECT
        and ticket["seed"] == 42,
        "wrong recovery registration",
    )
    retained = read(HERE / "stopped.json", REPORT)
    output = {}
    for i, arm in enumerate(ARMS):
        rid = "iterative-v4-" + arm.lower() + "-s42"
        root = ledger / "ledger" / rid / "005"
        archive = ledger / "interruptions" / "iterative-v4-9728" / rid
        cursor = read(archive / "latest.json")
        req = read(root / "request.json")
        manifest = read(root / "manifest.json")
        spec = read(root / "spec.json")
        config = read(root / "config.json")
        receipt = read(root / "receipt.json")
        j = x["jobs"][arm]
        check(
            cursor["step"] == STEP
            and digest(cursor) == ticket["cursors"][rid]
            and cursor["sha256"] == retained["reader"][arm]["checkpoint"]
            and read(archive / "verification.json")["audit"]["evidence"]
            == ticket["recovery"][rid],
            "wrong parent",
        )
        check(
            manifest["iterative_review"] == REVIEW
            and manifest["commit"] == COMMIT
            and manifest["release"] == RELEASE
            and manifest["before"] == 8 * i
            and manifest["spec"] == file_hash(root / "spec.json")
            and manifest["name"] == rid + "/005"
            and ticket["attempts"][rid] == "005"
            and spec["config"] == config
            and spec["minutes"] == ticket["minutes"][rid] == 480
            and spec["kind"] == "train"
            and spec["phase"] == manifest["phase"] == "screen"
            and digest(config) == ticket["recipes"][rid]
            and config["arm"] == arm
            and config["steps"] == STOP
            and config["seed"] == 42,
            "configuration drift",
        )
        check(
            receipt["job_id"] == j["job_id"]
            and all(
                j[k] == req[k]
                for k in (
                    "project_id",
                    "name",
                    "workspace_id",
                    "logic_compute_group_id",
                )
            )
            and j["name"] == "laland-v2-ic27-" + rid + "-005"
            and str(req["task_priority"]) == "4"
            and req["project_id"] != read(archive / "request.json")["project_id"]
            and int(req["max_running_time_ms"]) == 28_800_000
            and sha256(req["command"].encode()).hexdigest() == j["command"]
            and int(manifest["created"])
            <= int(j["created_at"]) // 1000
            <= x["observed"],
            "receipt or request mismatch",
        )
        output[arm] = dict(
            queued_utc=utc(int(j["created_at"]) / 1000),
            parent=cursor["sha256"],
            recipe=ticket["recipes"][rid],
            manifest=file_hash(root / "manifest.json"),
        )
    return dict(
        version="verified-ai-infra-queue-v1",
        observed_utc=utc(x["observed"]),
        projection=CAPTURE,
        ticket=REVIEW,
        worker=COMMIT,
        release=RELEASE,
        attempt="005",
        project="AI-Infra",
        prior=REPORT,
        step=STEP,
        positions_per_reader=TOKENS,
        stop=STOP,
        seed=42,
        readers=output,
        cost=costs,
        resources=resources,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("ledger", "projection"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(
        json.dumps(
            verify(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
