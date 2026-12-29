"""Reconcile two local volume observations against the verified 23-screen inventory."""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from retention_review import balance

HERE = Path(__file__).resolve().parent
PINS = (
    "266d0efafff3335062b1da2af3e50889807a9fa3cee6b8cb57b9bc0d8d53bcfb",
    "acaa8af0942f6eb13ae7cbc1ed8fd0aaa3e2e61e0b985059bb56cae94a8ba53d",
)
CHECKS = {
    "file_fsync",
    "directory_fsync",
    "same_directory_replace",
    "mmap_checksum",
    "flock_exclusion",
    "flock_acquisition",
    "cleanup",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load():
    reports = []
    for name, pin in zip(("a", "b"), PINS, strict=True):
        raw = (HERE / f"local-{name}.json").read_bytes()
        check(sha256(raw).hexdigest() == pin, "changed capacity record")
        reports.append(json.loads(raw))
    return reports


def verify(probe):
    check(
        probe["scope"] == "same_host"
        and probe["ok"] is True
        and probe["same_device"] is False
        and probe["capacity_reserved"] is False
        and probe["hardware_qualified"] is False
        and probe["payload_bytes"] == 262144
        and set(probe["checks"]) == CHECKS
        and all(v is True for v in probe["checks"].values()),
        "incomplete local test",
    )
    for k in ("private", "candidate"):
        spec = probe[k]
        check(
            all(type(x) is int for x in spec.values())
            and 0 <= spec["available_bytes"] <= spec["total_bytes"]
            and spec["total_bytes"] > 0,
            "invalid volume figures",
        )
    return datetime.strptime(probe["utc"], "%Y-%m-%dT%H:%M:%SZ")


def capacity(first, repeat):
    check(verify(first) < verify(repeat), "two ordered runs required")
    free = {}
    for k in ("private", "candidate"):
        check(first[k]["total_bytes"] == repeat[k]["total_bytes"], "changed volume")
        free[k] = min(first[k]["available_bytes"], repeat[k]["available_bytes"])
    progress = balance.estimate()
    inventory = balance.verified(balance.REPORTS / "retention-21.json", balance.INVENTORY)
    check(
        progress["approved"] is False
        and progress["completed_screens"] == 23
        and progress["local_only"] == 33
        and not inventory["ready_to_train"],
        "different roster",
    )
    models = inventory["tensor_bytes"]
    pairs = [
        a["transfer_bytes"] + b["transfer_bytes"]
        for a in models
        for b in models
        if a["loop"] and not b["loop"]
    ]
    check(len(pairs) == 207 and len(inventory["scheduled_writes"]) == 112, "wrong pair catalog")
    # Up to four concurrent 200M temporary writes. After that phase, one 1B
    # synthetic calibration scratch is live and dropped at exit. Those two
    # reservations do not overlap. Include the allowed calibration overhead.
    primary_transient = max(
        4 * max(x["confirmation_bytes"] for x in models),
        max(x["transfer_bytes"] for x in models) + 32 * 2**20,
    )
    # Simultaneous new writes by candidate and control, one per worker.
    transfer_transient = max(pairs)
    scenarios = {}
    for key in ("4-fixed", "4-illustrative"):
        earlier = progress["scenarios"][key]["reserve_repeat"]
        case = inventory["scenarios"][key]
        transfer = max(pairs) * case["checkpoint_counts"]["full"]
        check(transfer == case["byte_ranges"]["transfer"]["maximum"], "inconsistent pair sizing")
        all_local = earlier["all_phases"]["maximum"]
        through = earlier["through_confirmation"]["maximum"]
        scenarios[key] = dict(
            current_volume_only_tensor_bytes=all_local,
            current_volume_only_shortfall=max(0, all_local - free["private"]),
            private_through_confirmation=through,
            private_with_transient=through + primary_transient,
            private_margin=free["private"] - through - primary_transient,
            candidate_pair=transfer,
            candidate_with_transient=transfer + transfer_transient,
            candidate_margin=free["candidate"] - transfer - transfer_transient,
        )
    return dict(
        approved=False,
        remote_visibility_verified=False,
        capacity_reserved=False,
        completed_screens=23,
        pairs=len(pairs),
        free_bytes=free,
        primary_transient=primary_transient,
        transfer_transient=transfer_transient,
        transfer_writes=2 * len(inventory["scheduled_writes"]),
        largest_scheduled_write_bytes=max(pairs) * len(inventory["scheduled_writes"]),
        scenarios=scenarios,
    )


if __name__ == "__main__":
    print(json.dumps(capacity(*load()), sort_keys=True, indent=2, allow_nan=False))
