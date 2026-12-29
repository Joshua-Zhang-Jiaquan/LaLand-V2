"""Probability calibration, selective risk, and identical-input falsification."""

import math
import torch
from .calibration import label


def counts(sample):
    valid = sample.info.complete
    return dict(
        n=len(valid),
        complete=int(valid.sum()),
        correct=int(sample.correct.sum()),
        impossible=int(sample.unreachable.sum()),
        impossible_proposed=int((valid & sample.unreachable).sum()),
    )


def metrics(p, y):
    # Equal-width bins with the right endpoint one in the last bin.
    y = y.double()
    err = p - y
    ix = (10 * p).long().clamp_max(9)
    ece = p.new_zeros(10).scatter_add_(0, ix, err).abs().sum() / len(p)
    proper = torch.where(y > 0, p, 1 - p)
    return dict(
        mean=float(p.mean()),
        brier=float(err.square().mean()),
        log_loss=float(-proper.clamp_min(1e-12).log().mean()),
        ece=float(ece),
    )


def assess(rule, sample):
    p = rule.probability(sample.info)
    keep = rule.decide(sample.info)
    assert (keep <= sample.info.complete).all()
    assert (p[~sample.info.complete] == 0).all()
    assert p.isfinite().all() and (p >= 0).all() and (p <= 1).all()
    measures = {k: round(v, 7) for k, v in metrics(p, sample.correct).items()}
    return dict(
        **measures,
        kept=int(keep.sum()),
        wrong=int((keep & ~sample.correct).sum()),
        impossible_kept=int((keep & sample.unreachable).sum()),
        p90_kept=int((p > 0.9).sum()),
        p90_wrong=int(((p > 0.9) & ~sample.correct).sum()),
    )


def paired_check(reader, rules, positive, negative):
    assert all(torch.equal(a, b) for a, b in zip(positive.pair, negative.pair, strict=True))
    a, b = label(reader, positive), label(reader, negative)
    assert all(torch.equal(x, y) for x, y in zip(a.info, b.info, strict=True))
    assert b.unreachable.all() and not b.correct.any()
    active = a.correct
    assert active.any()
    values = {}
    for key, rule in rules.items():
        p = rule.probability(a.info)
        q = rule.probability(b.info)
        assert torch.equal(p, q)
        keep = rule.decide(a.info)
        assert torch.equal(keep, rule.decide(b.info))
        prob = p[active]
        brier = float(((1 - prob).square() + prob.square()).mean() / 2)
        nll = float(-((1 - prob).clamp_min(1e-12).log() + prob.clamp_min(1e-12).log()).mean() / 2)
        assert brier >= 0.25 - 1.0e-12 and nll >= math.log(2) - 1.0e-12
        values[key] = dict(
            kept_each=int((keep & active).sum()), brier=round(brier, 7), log_loss=round(nll, 7)
        )
    return dict(pairs=len(active), informative=int(active.sum()), identical=True, rules=values)
