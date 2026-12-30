"""Verify linked and ordinary decisions using published receipts only."""

from copy import deepcopy

import pytest

from signature_dev import text


@pytest.fixture
def row():
    return text.load()


def test_registered_outcome(row):
    effects = text.review_text(row)
    expected = all(
        v["effects"]["minus_protected"]["overall"]["upper"]["mean"] <= 0.001
        for v in row["results"]["effects"]["lookup"]["lengths"].values()
    )
    assert text.qualifies(True, effects) is expected
    assert not text.qualifies(False, effects)
    assert text.decision() is expected


def test_boundary_preserves_equality(row):
    effects = deepcopy(text.review_text(row))
    for n in ("4096", "16384"):
        effects["lookup"][n]["minus_protected"] = (0.0, 0.001)
    assert text.qualifies(True, effects)
    effects["lookup"]["4096"]["minus_protected"] = (0.0, 0.00100000000001)
    assert not text.qualifies(True, effects)


@pytest.mark.parametrize(
    "reason",
    ["scope", "support", "decision", "comparison", "lower", "count", "pair", "partial", "shift"],
)
def test_wrong_release(row, reason):
    tally = row["results"]["coverage"]["4096"]
    record = row["results"]["effects"]["lookup"]
    doc = record["lengths"]["4096"]
    if reason == "scope":
        row["source"]["eligible_for_nomination"] = True
    if reason == "pair":
        row["source"]["paired_sha256"] = "0" * 64
    if reason == "support":
        tally["lookup"]["seen"] = 3000
    if reason == "decision":
        doc["active_blocks"] += 1
    if reason == "comparison":
        doc["effects"]["minus_always"]["overall"]["upper"]["mean"] += 0.03
    if reason == "lower":
        doc["effects"]["full_nll"]["domains"]["math"]["lower"]["mean"] = 1e9
    if reason == "count":
        doc["correct_top"] += 1
    if reason == "partial":
        del row["results"]["effects"]["affine"]
    if reason == "shift":
        record["short_minus_full"]["full_nll"]["upper"]["mean"] += 0.1
    with pytest.raises(ValueError):
        text.review_text(row)
