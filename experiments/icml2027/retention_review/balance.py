"""Reconcile the frozen inventory with the 17 closed development models, without data access."""

import hashlib
import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[3] / "results" / "icml2027" / "qualification"
INVENTORY = "c993a3164c99efb9b1ca4f9518a3ed8421be4fc1f585242386c675217a36e09d"
REHEARSAL = "16e5336c4f9bf7a07f7fa4c6d386ce41ff2eff904cd391907402b99467c77679"
OBSERVED = "2026-12-29T17:05:01Z"
AVAILABLE = 868388700160
LOCAL = 33


def verified(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("unrecognized aggregate")
    return json.loads(raw)


def charges(catalog, case, finished, available):
    """Drop only the already present screens. The range of possible pairs is unchanged."""
    if type(available) is not int or available < 0:
        raise ValueError("invalid available capacity")
    if not set(finished) <= set(catalog):
        raise ValueError("unknown arm")
    pending = sorted(set(catalog) - set(finished))
    count = case["checkpoint_counts"]["screen"]
    size = sum(catalog[i]["confirmation_bytes"] * count for i in pending)
    delta = case["remaining_screen_bytes"] - size
    if delta < 0:
        raise ValueError("missing previously completed arm")

    def adjusted(key):
        lo, hi = [case["byte_ranges"][key][k] - delta for k in ("minimum", "maximum")]
        if lo < size or hi < lo:
            raise ValueError("inconsistent storage projection")
        return dict(
            minimum=lo,
            maximum=hi,
            free_after_max=available - hi,
            missing_for_max=max(0, hi - available),
        )

    return dict(
        unsaved_screen_payloads=len(pending) * count,
        additional_screen_bytes=size,
        through_confirmation=adjusted("through_confirmation"),
        all_phases=adjusted("all_phases"),
    )


def estimate():
    plan = verified(REPORTS / "retention-21.json", INVENTORY)
    done = verified(REPORTS / "optimizer-17.json", REHEARSAL)
    catalog = {int(r["label"][:2]): r for r in plan["tensor_bytes"]}
    closed = {int(arm[1:3]) for arm in done["checked"]}
    if len(closed) != 17 or set(plan["completed_architecture_screens"]) - closed or LOCAL in closed:
        raise ValueError("changed reference roster")
    return dict(
        available_bytes=AVAILABLE,
        measured_utc=OBSERVED,
        inventory=INVENTORY,
        rehearsal=REHEARSAL,
        approved=False,
        completed_screens=6 + len(closed),
        local_only=LOCAL,
        scenarios={
            k: dict(
                reserve_repeat=charges(catalog, c, closed, AVAILABLE),
                existing_local_files=charges(catalog, c, closed | {LOCAL}, AVAILABLE),
            )
            for k, c in plan["scenarios"].items()
        },
    )


if __name__ == "__main__":
    print(json.dumps(estimate(), sort_keys=True, indent=2, allow_nan=False))
