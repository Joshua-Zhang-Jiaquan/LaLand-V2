"""Resample direct differences of the paired path contributions for both checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import PAIRS, WIDTHS, HEADS, TOL, decompose, pair_means, summarize, require
from .__main__ import ROOT, sha, audit, compare

EVIDENCE = ROOT / "read_paths/evidence"
REPORTS = {
    8954: "6750ecb1c1313f1876c15a289a9aec68f5807a43026f98902462a4656c2a2985",
    10882: "1db77ccfe9f8798c56855763a6e57b354df5a8776eff276c18fe495010c91ea7",
}
CHANGE = "e7afaccdd39ca6926a7129aecce66ffc2489c9dd8032c7c7a41c92b1006bb4bc"


def summaries(start, end):
    """Pool each member with its reciprocal partner before computing intervals."""
    require(start.shape == end.shape == (PAIRS, 2, 2, 8, 2, 256), "underfilled panel")
    result = {}
    for h, name in enumerate(HEADS):
        for w, width in enumerate(WIDTHS):

            def terms(x):
                return decompose(x[:, :, w, :, h].swapaxes(-1, -2))

            before, after = map(terms, (start, end))
            for k, x in after.items():
                for part, means in pair_means(x - before[k]).items():
                    result[name + "_" + width, part, k] = means
                    if w:
                        result[name + "_extra", part, k] = (
                            means - result[name + "_" + WIDTHS[0], part, k]
                        )
    out = {}
    for (scope, part, k), v in summarize(result).items():
        out.setdefault(scope, {}).setdefault(part, {})[k] = v
    return out


def run(first, second):
    raw = (EVIDENCE / "change-10882.json").read_bytes()
    require(sha(raw) == CHANGE, "wrong change reference")
    d = json.loads(raw)
    require(
        d["studies"] == list(REPORTS.values()) and d["steps"] == list(REPORTS),
        "unpaired inputs",
    )
    require(
        d["arm"] == "F2"
        and d["version"] == "second-query-change-v1"
        and d["split"] == "training"
        and d["code"] == sha((EVIDENCE.parent / "trajectory.py").read_bytes()),
        "unrecognized analysis",
    )
    data = []
    for (step, pin), path in zip(REPORTS.items(), (first, second), strict=True):
        file = EVIDENCE / f"step-{step}.json"
        verified, array = audit(path, file, pin, step, include_scores=True)
        check = json.loads((EVIDENCE / f"check-{step}.json").read_bytes())
        require(compare(verified, check) <= TOL, "numerical check drift")
        require(
            json.loads(file.read_bytes())["routes"] == d["routes"], "distinct addresses"
        )
        data.append(array)
    delta = summaries(*data)
    error = compare(delta, d["change"])
    n = sum(len(slot) for group in delta.values() for slot in group.values())
    require(error <= TOL and n == 126, "paired change mismatch")
    return dict(
        steps=list(REPORTS), source=CHANGE, max_abs=error, verified=n, pairs=PAIRS
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
