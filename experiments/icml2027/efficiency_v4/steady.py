"""Reconcile steady execution with independent per-board telemetry for the last 128 steps."""

import argparse
from hashlib import sha256
from itertools import islice
import json
from math import fsum
from pathlib import Path
from statistics import fmean

from .cost import ROLES, CARDS, check
from .measure import _gpu, read_role


def summarize(rows, epochs):
    check(len(rows) == 128 and len(epochs) == 128, "partial window")
    check(len({r["stage"] for r in rows}) == 1, "crosses a length boundary")
    check(
        all(t["step"] == rows[0]["step"] + i for i, t in enumerate(rows)),
        "nonconsecutive observations",
    )
    occupied = []
    for t in rows:
        step = t["step"]
        check(
            step in epochs and 0 < t["seconds"] < epochs[step] < float("inf"),
            "bad time",
        )
        if "dev" not in t:
            occupied.append((epochs[step] - t["seconds"], epochs[step]))
    check(
        len(occupied) >= 120
        and all(b[0] >= a[1] - 1e-3 for a, b in zip(occupied, occupied[1:])),
        "too many validation steps or overlapping sensors",
    )
    total = fsum(t["seconds"] for t in rows)
    positions = sum(t["width"] * t["batch"] for t in rows)
    return (
        dict(
            first=rows[0]["step"],
            last=rows[-1]["step"],
            updates=len(rows),
            eligible_for_sampling=len(occupied),
            stage=rows[0]["stage"],
            positions=positions,
            mean_seconds=total / len(rows),
            positions_per_second=positions / total,
            hours=CARDS * total / 3600,
            reported_mean_fraction=fmean(t["mean_board_fraction"] for t in rows),
        ),
        occupied,
    )


def block(root, arm, through):
    measured = read_role(root, arm, through)
    name = f"iterative-v4-{arm.lower()}-s42"
    folder = root / "results" / name
    with (folder / "training.jsonl").open() as f:
        rows = [json.loads(line) for line in islice(f, through - 128, through)]
    right = {t["step"]: t["hours"] for t in rows}
    epochs = {}
    with (folder / "cost.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            if e["event"] != "update":
                continue
            step = e["step"]
            if step in right and abs(e["hours"] - right[step]) < 1e-5:
                check(step not in epochs, "ambiguous credited time")
                epochs[step] = e["epoch"]
                if step == through:
                    break
    stats, windows = summarize(rows, epochs)
    sample = _gpu(root / "ledger" / name, windows)
    check(
        sample["snapshots"] > 0 and 0 < sample["mean_fraction"] <= 1,
        "bad board samples",
    )
    payload = json.loads((folder / f"step-{through:06d}.json").read_bytes())
    check(
        payload["tokens"] == rows[-1]["tokens"] == measured["positions"]
        and payload["hours"] == rows[-1]["hours"] == measured["trainer_hours"]
        and payload["source"] == measured["source"]
        and payload["recipe"]["arm"] == arm
        and payload["seed"] == 42,
        "changed endpoint",
    )
    ref = sha256(
        json.dumps(
            [rows, epochs, payload],
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return dict(
        **stats,
        observations=sample,
        through_positions=measured["positions"],
        through_credited_hours=measured["credited_hours"],
        through_trainer_hours=measured["trainer_hours"],
        source=measured["source"],
        release=measured["release"],
        checkpoint=payload["sha256"],
        fingerprint=ref,
    )


def audit(root, through):
    check(type(through) is int and through >= 128, "need 128 completed updates")
    values = {arm: block(root, arm, through) for arm in ROLES}
    for key in (
        "first",
        "last",
        "stage",
        "through_positions",
        "positions",
        "source",
        "release",
    ):
        check(len({r[key] for r in values.values()}) == 1, "incompatible windows")
    check(len({r["checkpoint"] for r in values.values()}) == 4, "repeated weights")
    here = Path(__file__).parent
    return dict(
        through=through,
        cards_per_job=CARDS,
        seed=42,
        arms=values,
        credited_hours=fsum(r["through_credited_hours"] for r in values.values()),
        trainer_hours=fsum(r["through_trainer_hours"] for r in values.values()),
        implementation=sha256(
            b"".join(
                (here / n).read_bytes() for n in ("steady.py", "cost.py", "measure.py")
            )
        ).hexdigest(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--through", required=True, type=int)
    print(
        json.dumps(
            audit(**vars(cli.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
