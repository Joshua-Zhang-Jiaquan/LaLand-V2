"""Reconcile the archived common-text measurements without loading any model."""

import json
from pathlib import Path

import pytest

from shared_text.compare import pair, validate

HERE = Path(__file__).resolve().parents[1]


def inputs():
    result = json.loads((HERE / "step-4096.json").read_bytes())
    prior = json.loads(
        (
            HERE.parents[2] / "results/icml2027/cycle-two/qwen4b-development.json"
        ).read_bytes()
    )
    evidence = json.loads(
        (HERE.parent / "revision_transfer/evidence/through-4096.json").read_bytes()
    )
    return result, prior, evidence["milestones"][-1]


def test_paired_sign_and_reproduction():
    r, prior, e = inputs()
    rows = r["readers"]
    assert pair(rows, r["reference"], prior, e) == r
    assert rows["F2"]["macro_bpb"] < rows["F1"]["macro_bpb"]
    assert rows["F2"]["copy_off"]["macro_bpb"] > rows["F1"]["copy_off"]["macro_bpb"]
    assert all(v["gap_to_reference_bpb"] > 1 for v in r["contrasts"].values())


@pytest.mark.parametrize(
    "case",
    ["checkpoint", "reference", "alias", "seed", "denominator", "missing", "identity"],
)
def test_incompatible(case):
    r, prior, e = inputs()
    rows = r["readers"]
    if case == "checkpoint":
        rows["F2"]["identity"]["checkpoint"] = "0" * 64
    elif case == "reference":
        r["reference"]["registration"]["info"]["revision"] = "changed"
    elif case == "alias":
        rows["H1"] = rows["H2"]
    elif case == "seed":
        rows["F1"]["identity"]["seed"] = 43
    elif case == "denominator":
        rows["H2"]["copy_off"]["domains"]["qa"]["bytes"] += 1
    elif case == "identity":
        rows["H2"]["identity"]["source"] = "0" * 64
    else:
        del rows["F1"]
    with pytest.raises(ValueError):
        pair(rows, r["reference"], prior, e)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -0.1])
def test_finite_rate(bad):
    r, _, _ = inputs()
    r["reference"]["domains"]["math"]["bpb"] = bad
    with pytest.raises(ValueError):
        validate(r["reference"])
