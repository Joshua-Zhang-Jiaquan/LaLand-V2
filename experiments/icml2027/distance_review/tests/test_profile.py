"""Exercise the public path only on fabricated three- and one-seed packets."""

from contextlib import contextmanager
import json
import re

import pytest
from claim_audit.tests.synthetic import build, reader, wire
from distance_review.review import profile_id, review
from distance_review.design import BUDGETS, LANGUAGES, ROLES


def commitment(args):
    return profile_id(published=args["published"], registered=args["registered"])


def test_pooled_three_seed_result_can_hide_a_zero_deepest_effect():
    args, sections = build("confirmation")
    for pairs in sections["packet"]["comparisons"].values():
        for pair in pairs:
            arm = pair["candidate"]
            predictions = sections["predictions"]["far"][arm["checkpoint"]]
            for row in arm["memory"]:
                if row["domain"] == "english" and row["depth"] == 9 and row["span"] == 524288:
                    # Exact in both branches. This intervention leaves the outcome unchanged.
                    row["removed"] = 1
                    source = row["source"]
                    predictions[source]["generated"][1] = sections["targets"]["far"][source][
                        "answer"
                    ][:]
    wire(args, sections)
    calls = []
    result = review(profile=commitment(args), reader=reader(sections, calls), **args)
    assert calls == ["packet", "predictions", "targets"]
    assert result["fixture"] and result["review_required"] and result["endpoint_changes"] is False
    assert result["status"] == "additional_diagnostics_only"
    assert result["interval"] == "seed and stratified documents"
    assert result["seeds"] == [42, 43, 44]
    assert result["sampling"]["simultaneous_cells"] == 40
    for basis in BUDGETS:
        en = result["diagnostics"][basis]["english"]
        zh = result["diagnostics"][basis]["chinese"]
        assert en["registered_pooled_net"]["candidate"]["ci95"] == pytest.approx([0.8, 0.8])
        assert en["minimum_over_depths"]["candidate"]["estimate"] == 0
        assert zh["minimum_over_depths"]["candidate"]["estimate"] == 1
        assert en["by_original_depth"][-1]["candidate"]["by_seed"] == [0, 0, 0]
        observed = en["by_evidence_location"]
        deepest = observed["original"]["by_actual_depth"][-1]
        outcome = deepest["counts"]["candidate"]
        assert deepest["documents"] == 20
        assert outcome["intact"] == outcome["removed"] == outcome["trials"] == 60
        assert outcome["initial_slot_zero"] == 0
        assert deepest["pointwise_intervention"]["paired"]["estimate"] == -1
        assert observed["replacement"]["remote"]["documents"] == 0
        assert observed["replacement"]["remote"]["counts"] == dict.fromkeys(ROLES)
        assert observed["replacement"]["closer"]["counts"]["candidate"]["latest"] == 300
        assert observed["replacement"]["closer"]["counts"]["control"]["stale"] == 300
        assert all(
            not b["documents"] and b["pointwise_intervention"] is None
            for b in observed["replacement"]["by_actual_depth"][5:]
        )
    text = json.dumps(result, allow_nan=False)
    assert not re.search(r"[0-9a-f]{64}", text)
    for key in ("source", "prompt", "run_id", "generated", "targets", "promotion", "approved"):
        assert f'"{key}"' not in text


def test_transfer_has_document_intervals_only():
    args, sections = build("transfer", power=False)
    result = review(profile=commitment(args), reader=reader(sections, []), **args)
    assert result["interval"] == "documents only" and result["seeds"] == [45]
    assert result["clocks"]["clock"] == "trainer_h100_hours"
    assert all(result["registered_checks"].values())
    for basis in BUDGETS:
        for language in LANGUAGES:
            group = result["diagnostics"][basis][language]
            assert group["registered_pooled_net"]["estimate"] == 1
            for row in group["by_original_depth"]:
                assert row["paired_gain"]["constant_draws"]
                assert row["paired_gain"]["by_seed"] == [1]
                assert row["paired_gain"]["conditional_document_lower"] < 0
                assert 0 < row["candidate"]["conditional_document_lower"] < 1


def test_commitment_and_privacy_preflight():
    args, sections = build("transfer")
    calls = []
    with pytest.raises(ValueError, match="^private distance profile rejected$"):
        review(profile="0" * 64, reader=reader(sections, calls), **args)
    assert not calls
    with pytest.raises(ValueError):
        review(
            profile=commitment(args),
            reader=reader(sections, calls),
            **(args | dict(sealed="0" * 64)),
        )
    assert not calls

    @contextmanager
    def denied(name):
        calls.append(name)
        raise RuntimeError("identifiable private detail")
        yield

    with pytest.raises(ValueError, match="^private distance profile rejected$") as caught:
        review(profile=commitment(args), reader=denied, **args)
    assert calls == ["packet"] and caught.value.__context__ is None


def test_generated_answer_tampering_even_with_recommitted_metadata():
    args, sections = build("transfer")
    candidate = sections["packet"]["comparisons"]["positions"][0]["candidate"]
    witness = next(iter(sections["predictions"]["far"][candidate["checkpoint"]].values()))
    witness["generated"][0] = [0] * 4
    wire(args, sections)
    calls = []
    with pytest.raises(ValueError, match="^private distance profile rejected$"):
        review(profile=commitment(args), reader=reader(sections, calls), **args)
    assert calls == ["packet", "predictions", "targets"]
