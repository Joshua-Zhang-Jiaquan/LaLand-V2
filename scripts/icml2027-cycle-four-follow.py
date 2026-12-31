"""Supervise a previously admitted training wave from its pinned checkout.

Default to monitoring only. With explicit advancement, only submit the next
registered stop for workers whose previous evidence passed verification.
"""

import argparse
import fcntl
import math
import os
from pathlib import Path
import runpy
import subprocess
import time

from cycle_four import campaign
from cycle_four.operator import shared
from confirmation_training.binding import bind
from dispatch_guard import admission
from data import read
from ops import controller as ops

PIN = "b457a518c53ae94f348bb982093d28309fcd2ef0ed5f713af8e93ba999b1a92d"
api = runpy.run_path(str(ops.REPO / "scripts/icml2027-cycle-four.py"))
# Load the corrected host-only endpoint checks separately from pinned worker
# modules. Every source identity and recipe still comes from the worker tree.
review = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "experiments/icml2027/cycle_four/review.py"
    ),
    run_name="cycle_four.host_review",
)
inspect = review["inspect"]
api["proposal"] = bind(api["proposal"], prepare=review["prepare"])
emit = api["emit"]
require = campaign.require
# Allow for first-step compilation, data reads, replay and stage scoring.
PROBE_MINUTES = {8954: 150, 11002: 180, 11514: 300, 11770: 510}


def next_stop(row):
    if row["status"] == "held at development gate":
        return None
    step = row["step"]
    require(
        row["passed"] or row["status"] == "paused at checkpoint",
        "unverified predecessor",
    )
    return next((s for s in campaign.STOPS if s > step), None)


def reservation(records, stop, snapshot):
    phase = campaign.phase(stop)
    funds = snapshot["charged_and_reserved"]
    room = min(
        ops.PHASE_HOURS[phase] - funds[phase],
        sum(ops.PHASE_HOURS.values()) - sum(funds.values()),
    )
    limit = min(2880, math.floor((room - 0.1) * 60 / (8 * len(records))))
    require(
        snapshot["committed"] + 8 * len(records) <= ops.CAP,
        "insufficient live capacity",
    )
    if stop in PROBE_MINUTES:
        minutes = PROBE_MINUTES[stop]
        require(minutes <= limit, "insufficient budget for qualification")
        return minutes
    expected = []
    for row in records.values():
        step = row["step"]
        require(
            next_stop(row) == stop
            and row["width"] == campaign.config.STEPS[stop - 2][1],
            "missing matching profile",
        )
        duration = sum(campaign.POSITIONS[step:stop]) / row["positions_per_second"]
        require(math.isfinite(duration) and duration > 0, "invalid projection")
        expected.append(duration / 60)
    longest = max(expected)
    require(
        longest * 1.05 + 20 <= limit, "stage projection exceeds remaining allocation"
    )
    return min(limit, math.ceil(longest * 1.45 + 45))


def observe(private, pilot, arms, stop):
    for delay in (30, 60, 120, 240, None):
        try:
            api["monitor"](private, pilot, arms, stop)
            # The capacity view is intentionally read-only. Persist the real
            # scheduler closures under the shared lease before review.
            with (private / "dispatch.lock").open("rb") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return admission.account(
                    private, read(pilot / "request-003.json"), pilot
                )
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            BlockingIOError,
        ):
            if not delay:
                raise
            emit("retry_observation", seconds=delay)
            time.sleep(delay)


def check(private, pilot):
    require(
        ops.git("rev-parse", "HEAD") == PIN
        and not ops.git("status", "--porcelain", "--untracked-files=no"),
        "changed checkout",
    )
    for root in (private, shared(pilot)):
        require(not (root / "pause").exists(), "dispatch paused")
        for arm in campaign.ROSTER:
            require(
                not (root / "results" / campaign.design(arm)["id"] / "pause").exists(),
                "reader paused",
            )


def supervise(private, pilot, stop, through):
    arms = list(campaign.ROSTER)
    records = {}
    attempts = {}
    while True:
        check(private, pilot)
        snapshot = observe(private, pilot, arms, stop)
        for arm in arms:
            previous = records.get(arm, {}).get("step", 0)
            row = inspect(private, pilot, arm, PIN)
            require(
                previous < row["step"] <= stop
                and (row["step"] == stop or row["status"] == "paused at checkpoint"),
                "unexpected cursor",
            )
            records[arm] = row
        emit("verified", records=records, round=campaign.decision(records))
        if through is None:
            return
        targets = {arm: next_stop(row) for arm, row in records.items()}
        remaining = [s for s in targets.values() if s is not None and s <= through]
        if not remaining:
            emit(
                "finished",
                held=[a for a, r in records.items() if not r["passed"]],
                through=through,
            )
            return
        stop = min(remaining)
        arms = [a for a, s in targets.items() if s == stop]
        attempts[stop] = attempts.get(stop, 0) + 1
        require(attempts[stop] <= 2, "repeated checkpoint pauses require review")
        check(private, pilot)
        minutes = reservation({a: records[a] for a in arms}, stop, snapshot)
        campaign.check_calendar(minutes)
        proposal = api["proposal"](private, pilot, PIN, arms, stop, minutes)
        check(private, pilot)
        # 'submit' enforces the exact ticket under the common lease, per worker.
        # Never retry a submission, including a partial wave or missing receipt.
        api["submit"](private, pilot, proposal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--from-steps", type=int, choices=campaign.STOPS, required=True)
    parser.add_argument("--advance-through", type=int, choices=campaign.STOPS)
    args = parser.parse_args()
    os.umask(0o077)
    private, pilot = args.private.resolve(), args.pilot.resolve()
    with (private / "cycle-four-follow.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(private, pilot, args.from_steps, args.advance_through)


if __name__ == "__main__":
    main()
