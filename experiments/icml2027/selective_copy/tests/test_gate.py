import json
import math
from pathlib import Path

import pytest
import torch

from pair_pointer import frozen_reader
from chain_pointer.reader import read_prefix
from selective_copy import observe, apply, frozen_rules
from selective_copy.calibration import Outcome, calibrate, fit, label, pool
from selective_copy.fixtures import Examples, arithmetic, ordinary, split, twins
from selective_copy.gate import Evidence, Rule
from selective_copy.report import assess, metrics, paired_check


@pytest.mark.parametrize("mode", ["chain", "sum", "missing_link", "markov", "update", "recurring"])
def test_frozen_gate_never_changes_accepted_scores(mode):
    m = frozen_reader()
    ex = ordinary(930002, mode, rows=32, test=True)
    original = m(ex.pair)
    for name in ("joint", "joint_expanded", "all_complete"):
        rule = frozen_rules()[name]
        pred, p, keep = apply(m, rule, ex.pair)
        assert torch.equal(pred.address[keep], original.address[keep])
        assert not pred.address[~keep].count_nonzero()
        assert (pred.fallback[~keep] == 1).all()
        assert (p[~keep] <= rule.threshold).all()


def test_irrelevant_prefix_and_symbol_relabeling():
    m = frozen_reader()
    prefix = torch.randint(50, (8, 2048), generator=torch.Generator().manual_seed(81))
    ranks = torch.tensor([[1, 116]]).expand(8, -1)
    obs = observe(m, read_prefix(prefix, ranks))[2]
    changed = prefix.clone()
    changed[:, 64:1024] += 40000
    for ids in (changed, 220000 - 3 * prefix):
        after = observe(m, read_prefix(ids, ranks))[2]
        assert all(torch.equal(a, b) for a, b in zip(obs, after, strict=True))


def test_answer_has_no_route_to_confidence():
    m = frozen_reader()
    x = ordinary(390281, "direct", rows=16, test=True)
    y = Examples(x.pair, x.answer + 1000000)
    left, right = label(m, x), label(m, y)
    assert left.correct.any() and not right.correct.any()
    assert all(torch.equal(a, b) for a, b in zip(left.info, right.info, strict=True))


@pytest.mark.parametrize("product", [True, False])
def test_symbolic_arithmetic_requires_an_unavailable_digit(product):
    total, operand = arithmetic(88173, 128, product)
    same = all(torch.equal(a, b) for a, b in zip(total.pair, operand.pair, strict=True))
    assert same
    assert label(frozen_reader(), total).unreachable.all()
    assert not label(frozen_reader(), operand).unreachable.any()


def test_indistinguishable_trials_enforce_proper_score_bound():
    m = frozen_reader()
    rules = frozen_rules()
    for pos, neg in twins(80120, 128).values():
        result = paired_check(m, rules, pos, neg)
        assert result["informative"] > 0
        for control in result["rules"].values():
            assert control["brier"] >= 0.25 - 1e-7
            assert control["log_loss"] >= math.log(2) - 1e-7


def test_tied_cutoff_is_conservative_and_ignores_incomplete():
    score = torch.tensor([0.1] * 25 + [0.7] * 20 + [0.9] * 4 + [1.0] * 51, dtype=torch.double)
    eligible = torch.arange(100) < 49
    pred = Evidence(eligible, score, score[:, None], score[:, None])
    held = Outcome(pred, torch.zeros_like(eligible), torch.ones_like(eligible))
    rule = calibrate(Rule("product", [], [], [], 0.0), held, 0.1)
    assert rule.threshold == 0.7
    assert int(rule.decide(pred).sum()) == 4
    assert calibrate(rule, held, 0.001).threshold == 1.0


def test_moments_solve_regularized_logistic_objective():
    m = frozen_reader()
    d = pool(label(m, s) for s in split(483211, 16).values())
    for key in ("joint", "prefix", "address", "platt"):
        fit_rule = fit(key, d)
        active = d.info.complete
        x = d.info.table(key)[active]
        mean = x.new_tensor(fit_rule.mean)
        z = (x - mean) / x.new_tensor(fit_rule.scale)
        p = fit_rule.probability(d.info)[active]
        residual = p - d.correct[active].double()
        slope = residual @ z / len(z) + 0.002 * x.new_tensor(fit_rule.coefficient)
        assert abs(float(residual.mean())) < 1e-8 and float(slope.abs().max()) < 1e-8


def test_empty_prefix_excludes_and_no_frozen_gradients():
    m = frozen_reader()
    pair = read_prefix(torch.empty(3, 0, dtype=torch.long), torch.full((3, 2), -1))
    scores = observe(m, pair)[2]
    for r in frozen_rules().values():
        assert not r.probability(scores).count_nonzero()
    with pytest.raises(ValueError):
        observe(m.train(), pair)


def test_metric_definition_and_held_replay():
    p = torch.tensor([0.5, 0.5], dtype=torch.double)
    y = torch.tensor([True, False])
    expected = metrics(p, y)
    assert expected["ece"] == 0 and expected["brier"] == 0.25
    assert expected["log_loss"] == pytest.approx(math.log(2))
    report = json.loads(
        (Path(__file__).resolve().parents[1] / "evidence" / "cpu_0.json").read_text()
    )
    m = frozen_reader()
    held = pool(label(m, s) for s in split(report["seed"] + 500, 256).values())
    for key, rule in frozen_rules().items():
        assert assess(rule, held) == report["results"]["core"]["rules"][key]
