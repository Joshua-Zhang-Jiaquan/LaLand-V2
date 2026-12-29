"""Inspect one active continuation. No model, score, checkpoint selection or job control."""

import argparse
import hashlib
import json
from pathlib import Path

from data import check, read
from evaluation.long_context import digest
from finalist_dev import clocks, records
from . import clock


def verify(lock, expected, name):
    check(digest(lock) == expected and lock["clock"] == clocks.VERSION
          and len(lock["screens"]) == 38 and 2 <= len(lock["finalists"]) <= 4
          and len(set(lock["finalists"])) == len(lock["finalists"])
          and name in lock["finalists"] and lock["tolerance"] == clock.TOLERANCE,
          "unregistered shortlist")
    selected = [lock["screens"][k] for k in lock["finalists"]]
    check({s["rounds"] > 1 for s in selected} == {True,False}
          and all(s["qualified"] is True and s["step"] == clock.SCREEN
                  and s["exit_hours"] + s["teacher_hours"] < lock["target_hours"]
                  for s in selected), "missing role or incomplete profile")
    return lock["screens"][name]


def progress(lock, expected, name, raw):
    """A point-in-time estimate cannot serve as evidence for matched scoring."""
    snap = verify(lock, expected, name)
    check(raw.endswith(b"\n"), "partial write, read again")
    note = records.progress(raw, expected_training=hashlib.sha256(raw).hexdigest(),
                            screen=snap, target=lock["target_hours"],
                            tolerance=lock["tolerance"])
    until = note["estimated_updates_to_lower"]
    left = note["estimated_updates_to_upper"]
    next_grid = note["next_regular_checkpoint"] - note["step"]
    ordinary = note["hours_per_ordinary_update"]
    if left < 0:
        label = "inspect_publication_history"
    elif until <= 0:
        label = "inside_window_check_publications"
    elif until <= next_grid <= left:
        label = "grid_may_intersect"
    else:
        label = "between_regular_saves"
    return dict(**note, status=label, remaining_seconds_to_lower=until*ordinary*3600/8,
                remaining_seconds_to_upper=left*ordinary*3600/8,
                charges_teacher_once=bool(snap["teacher"]), evidence=False)


def retention(step, previous):
    check(type(previous) is list and all(type(j) is int and j > 0 for j in previous),
          "invalid existing pins")
    check(step is None or (type(step) is int and clock.SCREEN <= step <= clock.END),
          "invalid continuation pin")
    pins = set(previous) | set(range(clock.SCREEN, clock.END + 1, clock.GRID))
    if step is not None:
        pins.add(step)
    return sorted(pins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--training", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(progress(read(args.lock), args.expected, args.name,
                              args.training.read_bytes()), indent=2, allow_nan=False))
