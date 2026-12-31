"""The same predeclared development panel, gated on the late training and dense replays."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from confirmation_training.binding import bind
from copy_state import check, development as original
from donor_65.members import read, sha
from window_gain import digest
from . import fit


def validate(report, expected, proof):
    """No model load or development packet read before all training checks."""
    check(
        report["binding"] == fit.registration()
        and report["records"] == 512
        and report["max_deployed_absolute_error"] <= 0.0002
        and report["results"]["eligible_development"] is True,
        "late training ineligible",
    )
    full = report["results"]["effects"]["16K"]["all"]
    check(
        full["C_minus_D"]["ci95"][0] > 0 and full["A_minus_D"]["mean"] > 0,
        "missing late gain",
    )
    check(
        proof["sample_split"] == "training"
        and proof["aggregate"] == expected
        and proof["receipt"] == report["receipt"]
        and proof["eligible_development"] is True
        and proof["numpy"] == str(np.__version__)
        and proof["torch"] == str(torch.__version__),
        "late training chain mismatch",
    )
    check(
        [(r["cohort"], r["width"]) for r in proof["audit"]]
        == [("screen", 16384), ("early", 16384), ("early", 4096)],
        "missing verification",
    )
    for item in proof["audit"]:
        check(
            item["scored"] == 256
            and item["cuts_passed"] == [0, 11]
            and item["deployed_max_absolute_nats"] <= 0.0002
            and item["max_normalization_error"] < 1e-10
            and set(item["max_absolute_nats"])
            == {*original.ALL, "C_minus_D", "A_minus_D"}
            and max(item["max_absolute_nats"].values()) < 1e-8,
            "failed numerical control",
        )
    return report["results"]["fits"]


def material(root, pilot, *, report, expected, proof, verified):
    fitted = read(report, expected)
    tested = read(proof, verified)
    weights = validate(fitted, expected, tested)
    path, base, docs, reference = original.parent.verified(
        root, pilot, 8834, "F2", fit.CHECKPOINT
    )
    inventory = original.check_inputs(pilot, docs)
    check(
        base["identity"]["source"] == fit.baseline.SOURCE
        and base["identity"]["release"] == fit.baseline.RELEASE
        and base["identity"]["step"] == 8834
        and base["identity"]["arm"] == "F2",
        "late release mismatch",
    )
    code = digest(
        [
            sha(Path(p))
            for p in (
                __file__,
                fit.__file__,
                fit.HERE / "DESIGN.md",
                original.HERE / "DEVELOPMENT.md",
                original.__file__,
                original.dense.__file__,
                original.literal.__file__,
                original.fractions.__code__.co_filename,
            )
        ]
    )
    header = dict(
        version="late-frozen-copy-state-v1",
        split="development",
        parent=base,
        ordered_inputs=inventory,
        training=expected,
        verification=verified,
        code=code,
        numpy=str(np.__version__),
    )
    return weights, path, header, docs, reference


def run(*, report, expected, proof, verified, **arguments):
    source = partial(
        material, report=report, expected=expected, proof=proof, verified=verified
    )
    evaluate = bind(original.run, material=source, train=fit.adapter)
    return evaluate(**arguments)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("pilot", "root", "private", "report", "proof"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("expected", "verified"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
