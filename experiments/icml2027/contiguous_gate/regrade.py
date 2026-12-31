"""Reconstruct the exploratory rule from validated full-history address interventions."""

import argparse
import json
from pathlib import Path

from data import check, sha
from evaluation.long_context import digest
from remote_cues import __main__ as original
from remote_cues.paired import strict

from . import effects


def source(root, pilot, arm, expected, private, receipt):
    reference = original.evaluate(
        root, pilot, 2048, arm, expected, private, receipt, True
    )
    loaded, chain = original.snapshot(private, receipt, True)
    check(
        loaded[0] == reference["binding"]
        and chain.hexdigest() == receipt == reference["receipt"],
        "changed source",
    )
    docs = [record["data"] for record in loaded[1:]]
    for row in docs:
        strict(row)
    return [effects.from_counterfactual(r) for r in docs], reference


def review(root, pilot, arm, expected, private, receipt):
    rows, reference = source(root, pilot, arm, expected, private, receipt)
    result = effects.summarize(rows)
    here = Path(__file__).parent
    for field, items in (("mean", "all"), ("first", "first")):
        old = reference["groups"]["other_remote"][field]["address"]["estimate"]
        gain = result["effects"][items]["gain_over_native"]["mean"]
        check(
            abs(gain + result["redirected"] * old / result["blocks"]) < 1.0e-10,
            "incompatible effect",
        )
    return dict(
        split="development",
        measurement="counterfactual-block-replay",
        reader=reference["binding"],
        inputs=digest(reference),
        receipt=receipt,
        analysis=digest(
            [
                sha(here / "DESIGN.md"),
                sha(effects.__file__),
                sha(__file__),
                sha(strict.__code__.co_filename),
            ]
        ),
        result=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pilot", "private"):
        parser.add_argument("--" + k, type=Path, required=True)
    for k in ("expected", "receipt"):
        parser.add_argument("--" + k, required=True)
    parser.add_argument("--arm", choices=("F1", "F2"), required=True)
    print(
        json.dumps(
            review(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
