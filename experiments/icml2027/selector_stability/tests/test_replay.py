"""Offline tests of public evidence and generated score records."""

import math
import numpy as np
import pytest
import torch
from chain_dev import mix
from selector_stability import text, answers, numerical
from selector_stability.gate import RULES, Decisions


def example():
    total = np.full((8, 4), 0.75)
    labels = np.arange(32).reshape(8, 4)
    top = labels.copy()
    top[2:4] = -1
    top[4:] += 1
    matched = (labels < 12) * 0.5
    use = np.arange(8) % 2 == 0
    miss = -float(np.log1p(-0.5 * total[matched == 0]).sum())
    support = -float(np.log(1 - 0.5 * total[matched > 0] + 0.25 * math.exp(5.0)).sum())
    row = dict(
        fingerprint="",
        suffix="",
        delta=miss + support,
        miss_penalty=miss,
        supported_delta=support,
        native_active=160.0,
        mass=24.0,
        gold_mass=6.0,
        touched=32,
        wrong_top=16,
        correct_top=8,
        address_supported=12,
        use_both=4,
    )
    return row, total, matched, top, labels, use


def test_document_mass_and_shape_controls():
    row, *args = example()
    decisions = {k: np.full(8, k != "native") for k in RULES}
    result = text.document(row, *args, decisions)
    assert result["mixed"]["upper"] == result["mixed"]["lower"] == row["delta"]
    assert result["native"]["lower"] == result["native"]["upper"] == 0
    for k in (
        "delta",
        "mass",
        "miss_penalty",
        "address_supported",
        "correct_top",
        "wrong_top",
        "use_both",
    ):
        with pytest.raises(ValueError):
            text.document({**row, k: row[k] + 1}, *args, decisions)
    decisions["stable"] = np.ones(32, dtype=bool)
    with pytest.raises(ValueError):
        text.document(row, *args, decisions)


def score(ok, first, nll):
    return dict(exact=ok, first=first, causal_nll=nll, first_nll=nll, masked_nll=nll)


def query(q, rule):
    return dict(
        native=score(0, 1, 5.0),
        mixed=score(1, 0, 1.0),
        addressed=1,
        changed_companion=q % 2,
        use_both=1,
        tokens=3 + q % 2,
        keep={k: k == "mixed" or rule == k for k in RULES},
        changes=0,
        support_all=True,
        miss_penalty=0.0,
        active=True,
        initial_error=0.0,
        ceiling_excess=0.0,
    )


def test_paired_token_weighting_and_first_is_distinct():
    docs = [[query(0, "stable"), query(1, "majority")] for _ in range(4)]
    stats = answers.grouped([docs, docs])["rules"]["stable"]
    assert stats["queries"] == 16 and stats["documents"] == 8 and stats["tokens"] == 56
    assert stats["accepted"] == stats["exact"] == stats["wins"] == 8 and stats["losses"] == 0
    assert stats["first_only"] == stats["exact_after_wrong_initial"] == 8
    assert stats["paired"]["answer_nll"]["estimate"] == pytest.approx(-12 / 7)
    assert stats["paired"]["exact"]["ci95"] == [0.5, 0.5]
    with pytest.raises(ValueError):
        answers.grouped([docs, docs[:-1]])


def test_prefix_receipt_reconciliation():
    labels = np.arange(4)
    slots = torch.arange(4)[None, :]
    mass = mix.Mass(torch.arange(32)[None], torch.zeros((1, 4, 32), dtype=torch.float64))
    mass.value[0, :, :4] = torch.eye(4, dtype=torch.float64)
    nll = -math.log(0.5 * math.exp(-3) + 0.5)
    selected = Decisions({k: torch.tensor([k != "native"]) for k in RULES}, torch.tensor([0]), None)
    prepared = (mass, slots, torch.tensor([1]), selected, 0)
    saved = dict(
        tokens=4,
        native=score(0, 0, 3.0),
        mixed=score(1, 1, nll),
        addressed=1,
        changed_companion=0,
        use_both=1,
    )
    assert answers.reconcile(prepared, labels, saved)["support_all"]
    for item, v in (
        ("addressed", 0),
        ("changed_companion", 1),
        ("use_both", 0),
        ("tokens", 3),
        ("mixed", score(1, 1, nll + 1.0)),
    ):
        with pytest.raises(ValueError):
            answers.reconcile(prepared, labels, {**saved, item: v})


def test_numerical_control():
    control = numerical.check()["results"]
    assert control["torch.float64"]["absolute_difference"] < 1e-9
    assert control["torch.float32"]["absolute_difference"] < answers.SANITY


def test_early_rejection_changed_completion(tmp_path):
    from selector_stability.__main__ import run

    (tmp_path / "complete.json").write_text("{}")
    with pytest.raises(ValueError, match="completion pin"):
        run(tmp_path, tmp_path, tmp_path, tmp_path)
