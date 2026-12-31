"""Replay and pair the pre- and post-65K ablations, retaining the same page order."""

import argparse
import json
from pathlib import Path

from donor_65.members import read, require, sha
from source_65.trajectory import same_cohort, STEPS

from . import run, progress


def paired(root, pilot, folder, expected):
    require(
        len(expected) == 2 and len(set(expected)) == 2, "need two distinct endpoints"
    )
    observed = []
    controls = []
    rows = []
    groups = []
    for step, pin in zip(STEPS, expected, strict=True):
        loc = folder / str(step)
        current = read(loc / "paths.json", pin)
        h = current["binding"]
        controls.append(read(loc / "source.json", h["prior"]))
        check, scores, labels = run.run(
            root,
            pilot,
            step,
            loc / "profile.json",
            loc / "source",
            loc / "source.json",
            h["prior"],
            loc / "paths",
            current["receipt"],
            replay=True,
        )
        require(current == check, "endpoint does not reproduce")
        observed.append(check)
        rows.append(scores)
        groups.append(labels)
    same_cohort(*controls)
    a, b = observed
    require(
        groups[0] == groups[1]
        and a["routes"] == b["routes"]
        and a["receipt"] != b["receipt"]
        and all(
            a["binding"][k] == b["binding"][k]
            for k in ("source", "inputs", "precision", "numpy", "torch")
        ),
        "different sources or ordered pages",
    )
    return dict(
        version="second-query-change-v1",
        steps=list(STEPS),
        split="training",
        arm="F2",
        studies=expected,
        code=sha(Path(__file__)),
        routes=a["routes"],
        change=progress(*rows, groups[0]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "folder"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--expected", nargs=2, required=True)
    print(
        json.dumps(
            paired(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
