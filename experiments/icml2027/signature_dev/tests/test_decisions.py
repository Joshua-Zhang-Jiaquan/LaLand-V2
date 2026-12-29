"""All examples and features are synthetic."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256

import pytest

from content_reader import panel
from evaluation import linked
from signature_dev import decisions as d, generation as g
from signature_gate import core


def classifier():
    row = [0] * 16
    key = bytes(row)
    model = core.Model([1] + [0] * 16, [[key.hex(), 5, 6, 1]])
    return row, model, core.Cutoff(0, Fraction(2, 3))


def test_known_unknown_and_incomplete():
    row, model, gate = classifier()
    original = d.decide(model, gate, row, [5] * 4)
    skipped = d.decide(model, gate, row, [5, 5, 5, -1])
    unknown = d.decide(model, gate, [1] * 16, [4] * 4)
    assert original.affine and original.lookup and original.seen
    assert unknown.affine and not unknown.lookup and not unknown.seen
    assert not any((skipped.affine, skipped.lookup, skipped.eligible))
    result = d.coverage([original, skipped, unknown, original])
    assert result["lookup"] == dict(accepted=2, distinct=1, seen=2)
    assert result["affine"] == dict(accepted=3, distinct=2, seen=2)
    assert result["eligible"] == 3 and result["seen_eligible"] == 2


def test_equal_thresholds_reject():
    row, model, _ = classifier()
    gate = core.Cutoff(1, Fraction(6, 8))
    now = d.decide(model, gate, row, [11] * 4)
    assert now.seen and now.eligible and not now.affine and not now.lookup


@pytest.mark.parametrize("ids", [[], [1] * 3, [1] * 5, [248070] * 4, [True] * 4])
def test_malformed_proposals(ids):
    row, model, gate = classifier()
    with pytest.raises(ValueError):
        d.decide(model, gate, row, ids)


def example(value):
    return dict(
        addressed=int(value),
        tokens=4,
        native=dict(exact=0, first=1, causal_nll=3.0),
        mixed=dict(exact=int(value), first=0, causal_nll=2.0),
    )


def test_whole_outcome_selected():
    sample = example(True)
    count = Counter()
    call = d.Decision(b"x", True, True, False, True)
    out = g.switched(sample, call, [count])
    assert out["native"] is sample["native"] and out["mixed"] is sample["mixed"]
    assert count["lookup_correct_address"] == 1 and count["lookup_minus_affine_wins"] == 1
    assert count["affine_correct_address"] == 0


def test_ineligible_call():
    with pytest.raises(ValueError):
        g.switched(example(False), d.Decision(b"x", False, False, False, True), [Counter()])


def test_paired_generation_and_switch_verification():
    calls = [d.Decision(b"x", True, True, False, True)] * 752
    docs = [
        dict(domain=language, task=task, answers=[example(True)] * 16)
        for language in linked.LANGUAGES
        for task in linked.TASKS
        for _ in range(4)
    ]
    trials = [
        dict(
            identity=dict(domain=language),
            scores={k: example(k == "original") for k in panel.CONDITIONS},
        )
        for language in linked.LANGUAGES
        for _ in range(20)
    ]
    trials[0]["scores"]["removed"]["tokens"] = 3
    with pytest.raises(ValueError, match="mismatched answer lengths"):
        g.apply(dict(linked=docs, single=trials), calls)
    trials[0]["scores"]["removed"]["tokens"] = 4
    value = g.apply(dict(linked=docs, single=trials), calls)
    assert value["single"]["net"]["metrics"]["net_exact"]["cells"]["lookup"]["estimate"] == 1
    z = value["linked"]["overall"]["metrics"]
    assert z["causal_nll"]["contrasts"]["lookup_minus_affine"]["estimate"] == -1
    assert z["first"]["contrasts"]["lookup_minus_affine"]["estimate"] == -1
    assert z["exact"]["contrasts"]["lookup_minus_affine"]["ci95"] == [1.0, 1.0]
    evidence = dict(
        switch_sha256=sha256(bytes([2]) * 752).hexdigest(),
        linked=dict(affine=0, lookup=512, affine_exact=0, lookup_exact=512, wins=512, losses=0),
        single=dict(affine=0, lookup=240, affine_exact=0, lookup_exact=40, wins=40, losses=0),
        estimate=1.0,
        ci95=[1.0, 1.0],
    )
    g.verify(value, calls, evidence)
    for bad in (
        {"switch_sha256": "f" * 64},
        {"estimate": 0.0},
        {"ci95": [0, 1]},
        {"single": dict(evidence["single"], losses=1)},
    ):
        with pytest.raises(ValueError):
            g.verify(value, calls, dict(evidence, **bad))


def test_trace_size_enforced():
    observer = d.Observer(None, None, None)
    with pytest.raises(ValueError):
        observer.generated()
    with pytest.raises(ValueError):
        observer.text("lookup")
    with pytest.raises(ValueError):
        g.apply({}, [])
