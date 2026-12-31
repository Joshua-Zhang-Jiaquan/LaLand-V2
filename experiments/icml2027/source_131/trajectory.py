"""Paired 65K-to-131K training change using both previously recorded archives."""

import argparse
import json
from pathlib import Path

from donor_65.members import read, require, sha

from . import FIRST, LENGTH, SHORT, STEPS, analysis, run

COMMON = (
    "version",
    "split",
    "not_before",
    "seed",
    "arm",
    "scored",
    "inputs",
    "reader",
    "sources",
    "precision",
    "numpy",
    "torch",
)


def same_cohort(earlier, later):
    a, b = earlier["binding"], later["binding"]
    require(
        all(a[k] == b[k] for k in COMMON)
        and set(a)
        == set(b)
        == set(COMMON) | {"step", "trained", "checkpoint", "profile", "gate_chains"}
        and a["not_before"] == FIRST
        and a["split"] == "training"
        and a["seed"] == 42
        and a["arm"] == "F2"
        and (a["step"], b["step"]) == STEPS
        and (a["trained"], b["trained"]) == (SHORT, LENGTH)
        and a["scored"] == LENGTH
        and a["checkpoint"] != b["checkpoint"]
        and a["profile"] != b["profile"]
        and earlier["receipt"] != later["receipt"]
        and set(a["gate_chains"]) == set(b["gate_chains"]) == {"F2"}
        and all(
            len(v) == 3 and v == b["gate_chains"][arm][:-1]
            for arm, v in a["gate_chains"].items()
        ),
        "different inputs, checkpoint order, methods or chain",
    )


def checked(root, pilot, private, profile, report, expected):
    stored = [read(file, pin) for file, pin in zip(report, expected, strict=True)]
    same_cohort(*stored)
    records = []
    for step, folder, ref, item in zip(STEPS, private, profile, stored, strict=True):
        restored, raw, flags, labels, repeats = run.recover(
            root,
            pilot,
            folder,
            step,
            ref,
            item["binding"]["profile"],
            item["receipt"],
            True,
        )
        require(restored == item, "endpoint report changed")
        records.append((raw, flags, labels, repeats))
    a, b = records
    require(a[2:] == b[2:], "unmatched domains or repetition classes")
    return dict(
        version="source-131-change-v1",
        split="training",
        steps=list(STEPS),
        reports=expected,
        ordered_agree=stored[0]["ordered"] == stored[1]["ordered"],
        implementation=sha(Path(__file__)),
        results=analysis.change(a[0], a[1], *b),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("private", "profile", "report", "expected"):
        parser.add_argument(
            "--" + name,
            nargs=2,
            type=str if name == "expected" else Path,
            required=True,
        )
    print(
        json.dumps(
            checked(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
