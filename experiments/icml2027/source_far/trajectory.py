"""Replay both endpoint archives and pair the effect at each target before resampling."""

from pathlib import Path
import json
import argparse

from donor_65.members import read, require, sha
from source_65.trajectory import same_cohort
from . import progression, run


def linked(root, pilot, folder, expected):
    """Use two fixed private subdirectories named with the step numbers."""
    require(len(expected) == 2, "need two independent receipts")
    values = []
    reports = []
    linked = []
    for step, pin in zip((8954, 10882), expected, strict=True):
        loc = folder / str(step)
        report = read(loc / "far.json", pin)
        source = read(loc / "source.json", report["binding"]["study"])
        linked.append(source)
        actual, v, flags, labels, repeats = run.run(
            root,
            pilot,
            step,
            loc / "profile.json",
            loc / "source",
            loc / "source.json",
            report["binding"]["study"],
            loc / "far",
            report["receipt"],
            replay=True,
        )
        require(report == actual, "supplement replay failed")
        reports.append(report)
        values.append((v, flags, labels, repeats))
    same_cohort(*linked)
    require(
        values[0][2:] == values[1][2:]
        and reports[0]["binding"]["source"] == reports[1]["binding"]["source"]
        and reports[0]["receipt"] != reports[1]["receipt"],
        "supplement cohort changed",
    )
    return dict(
        implementation=sha(Path(__file__)),
        split="training",
        steps=[8954, 10882],
        reports=expected,
        arm="F2",
        results=progression(*values[0][:2], *values[1]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "folder"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected", nargs=2, required=True)
    print(
        json.dumps(
            linked(**vars(parser.parse_args())),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
