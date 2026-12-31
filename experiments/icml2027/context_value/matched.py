"""Recompute the first registered 24 trainer-hour crossing of each live reader."""

import argparse
import json
from pathlib import Path

from cycle_four import campaign, layout
from data import read
from evaluation.long_context import digest, is_hash
from training import audit

from . import ARMS, COUNT, DOMAINS, DRAWS, check, describe
from .__main__ import take

HOURS = 24.0


def compare(root, pilot, expected):
    check(is_hash(expected), "expected initial ticket digest")
    ticket = read(root / "locks" / campaign.VERSION / (expected + ".json"))
    check(
        digest(ticket) == expected
        and ticket["version"] == campaign.VERSION
        and ticket["panel"] == layout.PANEL
        and ticket["cases"] == layout.commitment(pilot, True)
        and ticket["suffixes"] == layout.commitment(pilot, False),
        "wrong initial registration",
    )
    paths = [root / "results" / campaign.design(arm)["id"] for arm in ARMS]
    match = audit.match(paths, HOURS, 0.02)
    entries, loss = {}, []
    for arm, path, row in zip(ARMS, paths, match["checkpoints"], strict=True):
        step = row["step"]
        check(row["id"] == path.name and row["stage"] == 0, "wrong arm or stage")
        info, values = take(root, step, arm, ticket, ticket["suffixes"])
        meta = read(path / f"step-{step:06d}.json")
        report = read(path / f"dev-{step}.json")
        check(
            meta["cost_steps"][str(HOURS)] == step
            and meta["sha256"] == row["sha256"] == info["checkpoint"]
            and report["retrieve"] is True
            and report["hours"] == row["hours"]
            and not info["blocked"],
            "changed cost checkpoint",
        )
        entries[arm] = dict(
            info,
            step=step,
            positions=row["positions"],
            trainer_hours=row["hours"],
            net={d: report["domains"][d]["net"] for d in DOMAINS[:2]},
        )
        loss.append(values)
    check(
        len({r["checkpoint"] for r in entries.values()}) == len(ARMS), "duplicate model"
    )
    return dict(
        split="development",
        registration=expected,
        seed=42,
        requested_trainer_hours=HOURS,
        tolerance=match["tolerance"],
        within_tolerance=match["within_tolerance"],
        max_relative_overshoot=match["max_relative_overshoot"],
        documents=COUNT * len(DOMAINS),
        draws=DRAWS,
        metrics=entries,
        effects=describe(loss) if match["within_tolerance"] else None,
        promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--expected", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.root, args.pilot, args.expected),
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )
