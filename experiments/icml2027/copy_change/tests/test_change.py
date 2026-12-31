"""Use synthetic scores and identities only."""

from copy import deepcopy

import numpy as np
import pytest

import copy_change as change


def panel():
    parent = {
        key: key
        for key in ("code", "panel", "precision", "registration", "torch", "version")
    }
    parent["identity"] = dict(arm="F2", step=2048, seed=42, cycle=4)
    a = dict(
        documents=236,
        targets=60416,
        receipt="old",
        binding=dict(
            parent=parent,
            ordered_inputs="one",
            split="development",
            training=change.early.REPORT,
            verification=change.early.VERIFY,
            numpy=str(np.__version__),
        ),
    )
    b = deepcopy(a)
    b["receipt"] = "new"
    b["binding"]["parent"]["identity"]["step"] = 8834
    b["binding"].update(
        decision=change.DECISION,
        early_fit=change.early.REPORT,
        early_audit=change.early.VERIFY,
    )
    return a, b


def test_requires_same_inputs_methods_and_distinct_receipts():
    a, b = panel()
    change.check_panel(a, b)
    for key in ("ordered_inputs", "split", "early_fit", "decision", "early_audit"):
        altered = deepcopy(b)
        altered["binding"][key] = "changed"
        with pytest.raises(ValueError, match="different development data"):
            change.check_panel(a, altered)
    for key in ("step", "arm", "seed", "cycle"):
        altered = deepcopy(b)
        altered["binding"]["parent"]["identity"][key] = 17
        with pytest.raises(ValueError, match="unmatched checkpoint"):
            change.check_panel(a, altered)
    b["receipt"] = a["receipt"]
    with pytest.raises(ValueError, match="different development data"):
        change.check_panel(a, b)


def score(a, c, d, extra=0):
    # Identical document effects across domains, different levels per document.
    x = np.arange(236, dtype=float).reshape(4, 59)
    return {
        k: {"A": x + a, "C": x + c, "D": x + d - (extra if k == "16K" else 0)}
        for k in ("4K", "16K")
    }


def test_paired_intervals_and_signs():
    data = change.differences(score(10, 9, 5, 2), score(7, 6, 5, 1), score(7, 5, 3, 1))
    report = change.intervals(data)
    row = report["16K"]
    for key, want in {
        "original_drop": 3,
        "static_early": 6,
        "static_frozen": 2,
        "static_refit": 3,
        "static_frozen_change": -4,
        "static_refit_effect": 1,
        "static_separate_change": -3,
    }.items():
        change.match(row[key], dict(mean=want, ci95=[want, want]))
    assert report["16K_minus_4K"]["static_frozen_change"]["mean"] == -1
    drift = deepcopy(row["static_refit"])
    drift["ci95"][1] += 1e-5
    with pytest.raises(ValueError, match="published effect"):
        change.match(row["static_refit"], drift)


def test_refit_must_leave_frozen_unadjusted_outputs_unchanged():
    with pytest.raises(ValueError, match="base model changed"):
        change.differences(score(10, 9, 5), score(7, 6, 5), score(8, 6, 5))


def test_private_replay_verifies_binding_chain_and_numerical_proof(monkeypatch):
    class Chain:
        def hexdigest(self):
            return "abc"

    monkeypatch.setattr(
        change.early.parent, "snapshot", lambda *args: ([{"index": 9}, 5], Chain())
    )
    report = dict(binding={"index": 9}, receipt="abc", numerical={"n": 1})
    parser = lambda rows: (rows, {"n": len(rows)})
    assert change.scores(None, report, parser) == [5]
    for k, v in (("binding", {}), ("receipt", "def"), ("numerical", {})):
        with pytest.raises(ValueError):
            change.scores(None, {**report, k: v}, parser)
