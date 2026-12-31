"""Measure endpoint changes on the identical reciprocal pairs with no model calls."""

import argparse
import json
from pathlib import Path

import numpy as np

from donor_65.members import require, read, sha
from . import analysis as a
from . import run

STEPS = (8954, 10882)
COMMON = (
    "version",
    "split",
    "not_before",
    "seed",
    "inputs",
    "reader",
    "sources",
    "precision",
    "numpy",
    "torch",
)


def same_cohort(earlier, later):
    early, late = earlier["binding"], later["binding"]
    require(
        (early["step"], late["step"]) == STEPS
        and early["split"] == "training"
        and late["not_before"] == 10883
        and early["seed"] == 42
        and set(early)
        == set(late)
        == set(COMMON) | {"step", "checkpoints", "profile", "gate_chains"}
        and early["gate_chains"] == {}
        and set(late["gate_chains"]) == {"F1", "F2", "H1", "H2"}
        and all(early[k] == late[k] for k in COMMON)
        and all(
            earlier[k] == later[k]
            for k in ("address_digest", "redirect_digest", "redirects")
        )
        and early["profile"] != late["profile"]
        and all(set(h["checkpoints"]) == set(a.READERS) for h in [early, late])
        and len({v for h in [early, late] for v in h["checkpoints"].values()}) == 4
        and earlier["receipt"] != later["receipt"],
        "endpoint selection, code or address changed",
    )


def change(early, late, labels):
    """Positive denotes falling loss or increasing gain. Pair at token level first."""
    require(set(early) == set(late) == set(a.READERS), "missing reader in trajectory")
    strata = a.checked_layout(labels)
    draws = a.weights(strata)
    improvements = {}
    for arm in a.READERS:
        start = a.contrast(early[arm].astype(np.float64))
        end = a.contrast(late[arm].astype(np.float64))
        improvements[arm] = a.comparison(end, start)
    # All entries now have the same sign orientation, including absolute losses.
    # A second call to comparison here would reverse the raw-loss interaction.
    improvements["F2_vs_F1"] = {
        mode: {
            name: x - improvements["F1"][mode][name]
            for name, x in improvements["F2"][mode].items()
        }
        for mode in a.KINDS
    }
    return {
        key: a.summarize(value, strata, draws) for key, value in improvements.items()
    }


def checked(root, pilot, private, profile, report, expected):
    """Require both hash-pinned endpoint reports and every private pair on replay."""
    originals = [read(p, h) for p, h in zip(report, expected, strict=True)]
    require(len(originals) == 2, "two endpoint reports required")
    same_cohort(*originals)
    recovered = []
    for step, saved, records, proof in zip(
        STEPS, originals, private, profile, strict=True
    ):
        actual, scores, labels = run.recover(
            root,
            pilot,
            records,
            step,
            proof,
            saved["binding"]["profile"],
            receipt=saved["receipt"],
            replay=True,
        )
        require(actual == saved, "aggregate replay changed")
        recovered.append((scores, labels))
    require(recovered[0][1] == recovered[1][1], "domain alignment changed")
    return dict(
        version="source-65-change-v1",
        steps=list(STEPS),
        implementation=sha(Path(__file__)),
        split="training",
        reports=expected,
        pairs=a.N // 2,
        seed=42,
        draws=10000,
        results=change(recovered[0][0], recovered[1][0], recovered[0][1]),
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
