"""Authenticate F1 and F2 results, then compare across matched documents."""

import argparse
import json
from pathlib import Path

from data import check
from evaluation.long_context import digest
from remote_cues.__main__ import evaluate, snapshot, verified
from . import compare, drift


def run(root, pilot, step, private, expected, receipt):
    records = []
    drift_checks = {}
    summaries = {}
    for arm, path, h, pin in zip(("F1", "F2"), private, expected, receipt, strict=True):
        summary = evaluate(root, pilot, step, arm, h, path, pin, True)
        _, info, _, ref = verified(root, pilot, step, arm, h)
        originals, _ = snapshot(path, pin, True)
        check(
            info == originals[0] == summary["binding"], "different reference metadata"
        )
        rows = [r["data"] for r in originals[1:]]
        drift_checks[arm] = drift(rows, ref)
        summaries[arm] = summary
        records.append(rows)
    result = compare(*records)
    for label, item in result.items():
        for arm, summary in summaries.items():
            old = summary["groups"][label]
            check(
                old["blocks"] == item["blocks"]
                and old["documents"] == item["documents"],
                "group count mismatch",
            )
            if item["blocks"]:
                for view in ("first", "mean"):
                    for name in ("context", "address", "remaining"):
                        check(
                            abs(
                                old[view][name]["estimate"]
                                - item[view][arm + "_" + name]["estimate"]
                            )
                            < 1.0e-10,
                            "independent estimate failed",
                        )
    return dict(
        step=step,
        split="development",
        seed=42,
        groups=result,
        context_drift=drift_checks,
        inputs={k: digest(v) for k, v in summaries.items()},
        checkpoints=dict(zip(("F1", "F2"), expected, strict=True)),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "root"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--private", nargs=2, type=Path, required=True)
    for name in ("receipt", "expected"):
        cli.add_argument("--" + name, nargs=2, required=True)
    cli.add_argument("--step", type=int, required=True)
    print(
        json.dumps(
            run(**vars(cli.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
