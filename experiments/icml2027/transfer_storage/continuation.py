"""Account for remaining writes at the 34-screen cutoff. No worker or scheduler access."""

import json
from hashlib import sha256

from retention_review import balance as retention
from . import balance

ROOT = retention.REPORTS.parent / "screens"
OBSERVATIONS = (
    "edbd2850c8721c68a6ef7fecc2a2df781fba193268f770c468646070ff6d9991",
    "c39ffbbe7b6874faf420848f6efa26aeb3fe84c4695c4aba3de26940d183e3ba",
)
PENDING = (20, 36, 37, 38)
REPORTS = "7eaeed35f4f2e545ab65cbc8b7924a19d117e2aced77eaca33387cd78f38b734"


def evidence(records, folder):
    """Permit subsequent additions to the live paired report without changing the snapshot."""
    ids = sorted(set(range(7, 39)) - set(PENDING))
    packet = {f"{i:02}": records.get(f"{i:02}") for i in ids}
    raw = json.dumps(packet, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    balance.check(sha256(raw).hexdigest() == REPORTS, "changed 34-screen roster")
    for i, row in packet.items():
        model = retention.verified(folder / (row["arm"] + ".json"), row["report"])
        balance.check(
            model["step"] == row["step"] == 512
            and model["seed"] == 42
            and model["checkpoint"] == row["checkpoint"]
            and model["recipe"]["id"] == row["arm"]
            and row["arm"].startswith("s" + i + "-"),
            "unverified endpoint",
        )
    return ids


def project(readings, finished):
    plan = retention.verified(retention.REPORTS / "retention-21.json", retention.INVENTORY)
    catalog = {int(r["label"][:2]): r for r in plan["tensor_bytes"]}
    balance.check(
        sorted(set(catalog) - set(finished)) == list(PENDING)
        and len(finished) == 28
        and set(finished) <= set(catalog),
        "wrong continuation cutoff",
    )
    base = balance.capacity(*readings)
    free = base["free_bytes"]["private"]
    for key, row in base["scenarios"].items():
        case = plan["scenarios"][key]
        forecast = retention.charges(catalog, case, finished, free)
        current = forecast["through_confirmation"]["maximum"]
        all_local = forecast["all_phases"]["maximum"]
        saved = row["private_through_confirmation"] - current
        balance.check(
            saved > 0 and saved == row["current_volume_only_tensor_bytes"] - all_local,
            "changed pair envelope",
        )
        future = forecast["additional_screen_bytes"]
        finalists = case["byte_ranges"]["finalists"]["maximum"]
        peak = current + base["primary_transient"]
        row.update(
            completed_payloads_removed_from_forecast=saved,
            pending_screen_bytes=future,
            finalist_grid_and_extra_bytes=finalists,
            private_margin_after_finalists=free - future - finalists - base["primary_transient"],
            private_through_confirmation=current,
            private_with_transient=peak,
            private_margin=free - peak,
            current_volume_only_tensor_bytes=all_local,
            current_volume_only_shortfall=max(0, all_local - free),
        )
    base.update(
        completed_screens=6 + len(finished),
        pending_screens=list(PENDING),
        verified_screen_receipts_sha256=REPORTS,
        scope="development_host",
        times_utc=[r["utc"] for r in readings],
    )
    return base


def snapshot():
    runs = json.loads((ROOT / "paired.json").read_bytes())["runs"]
    readings = [
        retention.verified(balance.HERE / f"preflight-34-{tag}.json", pin)
        for tag, pin in zip("ab", OBSERVATIONS, strict=True)
    ]
    return project(readings, evidence(runs, ROOT))


if __name__ == "__main__":
    print(json.dumps(snapshot(), sort_keys=True, indent=2, allow_nan=False))
