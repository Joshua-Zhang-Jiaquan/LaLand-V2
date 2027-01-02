"""Check every accepted prefix against a separate offline expert calculation."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from relay_pair.ingest import pinned
from .collect import load, DESIGN, PIN
from .groups import require
from .replay import document, cases, POLICIES

WEIGHTS = np.array([1, 1, 2, 8, 2, 1, 1], np.float64)/16.
ODDS = np.array([.125, .25, .5, 1., 2., 4., 8.])


def evidence(mass, groups):
    """Retrospective only. Every column represents one fixed expert path."""
    listed, other, unseen = mass.T
    first = groups == 0
    last = groups == 2
    residual = unseen + other
    prior = np.outer(WEIGHTS, WEIGHTS).ravel()

    def binary(a, b, indicator):
        total = (a + b)[:, None]
        denominator = a[:, None]*ODDS + b[:, None]
        scale = np.divide(total, denominator, out=np.ones_like(denominator), where=denominator > 0)
        return np.where(indicator[:, None], ODDS, 1.) * scale

    root = binary(listed, residual, first)
    second = binary(unseen, other, last)
    second[first] = 1.
    direct = binary(unseen, listed + other, last)
    joint = (root[:, :, None] * second[:, None, :]).reshape(len(first), -1)

    def cumulative(ratios, weights):
        fixed = np.log(ratios).cumsum(0)
        require(np.isfinite(fixed).all(), "invalid expert path")
        return np.logaddexp.reduce(fixed + np.log(weights)[None, :], axis=1)

    return dict(original=np.zeros(len(first)), static=np.log(joint @ prior).cumsum(),
                tree=cumulative(joint, prior), listed=cumulative(root, WEIGHTS),
                novel=cumulative(direct, WEIGHTS))


def audit(matrices, comparison):
    maximum = {p: 0. for p in POLICIES}
    n = 0
    means = {}
    for k, f, a in cases(matrices):
        check = evidence(f.mass, a.group)
        n += len(a.loss)
        for p in POLICIES:
            loss, *_ = document(f, a, p)
            gap = float(np.abs((a.loss-loss).cumsum()-check[p]).max())
            require(gap < 1.e-9, "posterior differs from prior times path likelihood")
            maximum[p] = max(maximum[p], gap)
            means.setdefault((k, p), []).append(a.loss.mean()-check[p][-1]/len(a.loss))
    require(len(comparison["levels"]) == len(means) == 10, "incomplete policy set")
    for row in comparison["levels"]:
        source = means.pop((row["reader"], row["policy"]))
        require(len(source) == 64 and abs(float(np.mean(source))-row["loss"]["mean"]) < 1.e-12,
                "mean does not match offline expert replay")
    return dict(prefixes=n, policies=len(POLICIES), joint_paths=49, max_abs_nats=maximum)


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("frozen", type=Path)
    p.add_argument("panel", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("sha256")
    a = p.parse_args()
    report = pinned(a.result, a.sha256)
    matrices, _, source = load(a.frozen, a.panel, a.observations, report["receipt"])
    require(report["source"] == source and report["design"] == DESIGN and report["frozen"] == PIN,
            "different reader")
    print(json.dumps(dict(result=a.sha256, **audit(matrices, report["comparison"])), allow_nan=False))


if __name__ == "__main__":
    main()
