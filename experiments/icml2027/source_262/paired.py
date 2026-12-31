"""Recheck both completed archives. Publish only case-level effects and aggregate work."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from donor_65.members import require, sha
from window_gain import digest
import source_262_stats as stats
from . import capture, eligibility, roster


def combine(reports, scores):
    require(
        tuple(reports) == tuple(scores) == eligibility.ARMS,
        "expected only the two flat readers in order",
    )
    arms = []
    steps = set()
    for key in eligibility.ARMS:
        row = reports[key]
        meta = row["binding"]
        record = meta["training_decision"]
        anchor = record["identity"]
        step = meta["step"]
        require(
            meta["split"] == "training"
            and meta["eligible_for_selection"] is False
            and meta["arm"] == key == anchor["arm"]
            and meta["inputs"] == capture.INPUTS
            and step == anchor["step"]
            and step in eligibility.STEPS
            and meta["seed"] == anchor["seed"] == 42
            and anchor["cycle"] == 4,
            "wrong reader provenance",
        )
        steps.add(step)
        arms.append(
            dict(
                arm=key,
                checkpoint=anchor["checkpoint"],
                positions=anchor["positions"],
                decision=record["decisions"][-1],
                boundary=record["boundary"],
                receipt=row["receipt"],
                work=row["work"],
                report=digest(row),
            )
        )
    require(
        len(steps) == 1
        and arms[0]["positions"] == arms[1]["positions"]
        and all(
            arms[0][k] != arms[1][k]
            for k in ("checkpoint", "decision", "boundary", "receipt")
        ),
        "unmatched or duplicate trial",
    )
    step = steps.pop()
    return dict(
        schema="intact-sources-study-v1",
        eligibility=arms,
        split="training",
        eligible_for_selection=False,
        seed=42,
        study=roster.DESIGN,
        step=step,
        primary=step == 11650,
        cross_domain=True,
        distinct_parents=2,
        targets=2048,
        windows_per_parent=4,
        minimum_distance=262145,
        short=262144,
        full=266240,
        exchanged=3840,
        inputs=capture.INPUTS,
        implementation=digest(
            [
                sha(Path(__file__)),
                sha(Path(stats.__file__)),
                capture.code(),
            ]
        ),
        observations=stats.summarize(scores),
    )


def run(root, pilot, step, archives, boundaries, decisions, receipts):
    reports, scores = {}, {}
    for arm, directory, pin, chain, receipt in zip(
        eligibility.ARMS, archives, boundaries, decisions, receipts, strict=True
    ):
        reports[arm], scores[arm] = capture.recover(
            root=root,
            pilot=pilot,
            arm=arm,
            step=step,
            boundary=pin,
            chain=chain,
            private=directory,
            receipt=receipt,
            replay=True,
        )
    return combine(reports, scores)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--step", type=int, choices=eligibility.STEPS, required=True)
    parser.add_argument("--archives", type=Path, required=True, nargs=2)
    for name in ("boundaries", "decisions", "receipts"):
        parser.add_argument("--" + name, required=True, nargs=2)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), allow_nan=False, indent=2, sort_keys=True
        )
    )
