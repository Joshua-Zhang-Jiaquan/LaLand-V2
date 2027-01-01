"""Paired estimates for the generated equality task, conditional on the fitted seed.

All contrasts subtract the second named condition from the first, including NLL.
Accuracy is the fraction of individual rows correct. The two all-four metrics
are fractions of families. Retrieval counts are descriptive for intact only.
"""

from math import fsum, isfinite
from operator import itemgetter
from random import Random
import re

ARMS = ("P1", "P2", "D1", "D2")
LENGTHS = (640, 1280)
METRICS = ("nll", "accuracy", "all_greedy", "all_strict", "signed_margin")
_FAMILIES, _DRAWS, _SEED = 24, 10000, 42
_KEYS = {"arm", "mode", "length", "family", "digest", "greedy", "margin", "nll", "hits"}
_TRUTH = (91, 90, 90, 91)
_ABLATE = ("no_linear", "no_sparse", "no_memory")
_MODES = {
    arm: ("intact", *_ABLATE) + (("no_feedback",) if arm.endswith("2") else ())
    for arm in ARMS
}
_CONTRASTS = {
    "P2-P1": (("P2", "intact"), ("P1", "intact")),
    "D2-D1": (("D2", "intact"), ("D1", "intact")),
    **{
        f"{arm}-{mode}": ((arm, "intact"), (arm, mode))
        for arm in ARMS for mode in _MODES[arm][1:]
    },
}


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _quartet(row):
    g, m, n, h = (row[k] for k in ("greedy", "margin", "nll", "hits"))
    _need(
        all(type(v) is list and len(v) == 4 for v in (g, m, n, h))
        and all(type(x) is int and x >= 0 for x in g)
        and all(type(x) is float and isfinite(x) for x in m)
        and all(type(x) is float and isfinite(x) and x >= 0 for x in n)
        and all(type(x) is bool for x in h),
        "expected four ordered predictions, margins, losses and flags",
    )
    if row["mode"] == "no_memory":
        # Necessary implications only. The caller must check the complete logits
        # before discarding them. A margin subtracts two logits, and each NLL
        # subtracts a logit from logsumexp. Compare like-target NLLs within pairs.
        _need(
            max(m) - min(m) <= 4e-5 and abs(n[0] - n[3]) <= 4e-5
            and abs(n[1] - n[2]) <= 4e-5,
            "joint memory removal failed",
        )
    correct = sum(a == b for a, b in zip(g, _TRUTH, strict=True))
    signed = (m[0], -m[1], -m[2], m[3])
    return (
        fsum(n) / 4, correct / 4, int(correct == 4), int(min(signed) > 0),
        fsum(signed) / 4, sum(h) if row["mode"] == "intact" else 0,
    )


def _group(records):
    groups = {
        length: {(a, m): [None] * _FAMILIES for a in ARMS for m in _MODES[a]}
        for length in LENGTHS
    }
    _need(type(records) is list and len(records) == sum(map(len, groups.values())) * _FAMILIES,
          "incomplete equality panel")
    sources = {}
    for row in records:
        _need(type(row) is dict and row.keys() == _KEYS and all(type(k) is str for k in row),
              "unexpected equality record")
        arm, mode, n, i, pin = (row[k] for k in ("arm", "mode", "length", "family", "digest"))
        _need(
            type(arm) is str and arm in ARMS and type(mode) is str and mode in _MODES[arm]
            and type(n) is int and n in LENGTHS and type(i) is int and 0 <= i < _FAMILIES
            and type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin),
            "invalid treatment or family",
        )
        cells = groups[n][arm, mode]
        _need(cells[i] is None and sources.setdefault((n, i), pin) == pin,
              "duplicate or mismatched paired input")
        cells[i] = _quartet(row)
    _need(len(set(sources.values())) == len(LENGTHS) * _FAMILIES, "reused family input")
    return groups


def _describe(columns, intact):
    means = {k: fsum(v) / _FAMILIES for k, v in zip(METRICS, columns[:5], strict=True)}
    hits = sum(columns[5])
    return dict(
        **means,
        greedy_correct=int(4 * sum(columns[1])),
        greedy_families=sum(columns[2]),
        strict_families=sum(columns[3]),
        hit_rows=hits if intact else None,
        miss_rows=4 * _FAMILIES - hits if intact else None,
    )


def _quantile(ordered, p):
    position = (len(ordered) - 1) * p
    i = int(position)
    return ordered[i] + (ordered[i + 1] - ordered[i]) * (position - i)


def _effect(left, right, draws):
    # Pair before resampling. Keep only one column of bootstrap means live.
    diff = tuple(a - b for a, b in zip(left, right, strict=True))
    mean = fsum(diff) / _FAMILIES
    if min(diff) == max(diff):
        return dict(mean=mean, ci95=[mean, mean])
    ordered = sorted(fsum(pick(diff)) / _FAMILIES for pick in draws)
    return dict(mean=mean, ci95=[_quantile(ordered, p) for p in (0.025, 0.975)])


def summarize(records):
    """Validate every paired quartet and return case-free estimates for both lengths.

    Inputs are lists in 00, 01, 10, 11 order. The outer record order is arbitrary.
    Full-logit joint-removal validation is a prerequisite at the measurement site.
    """
    grouped = _group(records)
    rng = Random(_SEED)
    # Each selector stores 24 small integer references. Reuse it across all
    # lengths, arms, ablations and metrics without touching the global RNG.
    draws = [
        itemgetter(*(rng.randrange(_FAMILIES) for _ in range(_FAMILIES)))
        for _ in range(_DRAWS)
    ]
    lengths = {}
    for n, cells in grouped.items():
        columns = {k: tuple(zip(*rows, strict=True)) for k, rows in cells.items()}
        arms = {
            a: {m: _describe(columns[a, m], m == "intact") for m in _MODES[a]} for a in ARMS
        }
        contrasts = {
            name: {k: _effect(columns[left][j], columns[right][j], draws)
                   for j, k in enumerate(METRICS)}
            for name, (left, right) in _CONTRASTS.items()
        }
        lengths[str(n)] = dict(arms=arms, contrasts=contrasts)
    return dict(
        bootstrap=dict(
            seed=_SEED, draws=_DRAWS, families=_FAMILIES, rows=4 * _FAMILIES,
            generator="random.Random.randrange", interval="pointwise percentile", quantile="linear",
        ),
        lengths=lengths,
    )
