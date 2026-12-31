"""Prefix-only eligibility and post-score attribution for aligned targets."""

from pathlib import Path

import numpy as np

from suffix_cache.engine import N, check, collect, winners
from suffix_cache.oracle import _scan

HERE = Path(__file__).resolve().parent
PLAN = "1978b601ad1a142da741b41cddfeb6cd3530f67189902537e5856f1a39b7c24d"
PARTITIONS = (("no_entry", "entry"), ("unseen", "seen_no_hit", "correct"))


def lexical(ids):
    """The lookup and winners never see the current target. Outcome labels do."""
    check(isinstance(ids, np.ndarray) and ids.ndim == 2 and len(ids) > 0, "panel")
    active = np.zeros((len(ids), N), dtype=bool)
    observed = np.zeros_like(active)
    correct = np.zeros_like(active)
    for i, seq in enumerate(ids):
        rows = collect(seq)
        check(len(rows) == N, "incomplete postings")
        seen = set(seq[:-N].tolist())
        for j, row in enumerate(rows):
            t = len(seq) - N + j
            check(row == _scan(seq[:t]), "visible scan mismatch")
            active[i, j] = bool(row)
            eligible = {int(k[1]) for k in winners(row)}
            check(
                bool(eligible) == bool(row) and eligible.issubset(seen),
                "unknown successor",
            )
            label = int(seq[t])
            observed[i, j] = label in seen
            correct[i, j] = label in eligible
            seen.add(label)
    return dict(
        all=np.ones_like(active),
        no_entry=~active,
        entry=active,
        unseen=~observed,
        seen_no_hit=observed & ~correct,
        correct=correct,
    )


def decompose(x, masks):
    check(
        x.ndim == 2
        and x.shape[1] == N
        and x.dtype == np.float64
        and np.isfinite(x).all(),
        "invalid values",
    )
    check(
        set(masks) == {"all", *sum(PARTITIONS, ())}
        and all(m.dtype == np.bool_ and m.shape == x.shape for m in masks.values()),
        "invalid labels",
    )
    check(
        masks["all"].all() and not (masks["no_entry"] & masks["correct"]).any(),
        "invalid hits",
    )
    out = {k: np.where(m, x, 0.0) for k, m in masks.items()}
    for group in PARTITIONS:
        check(
            (sum(masks[k].astype(int) for k in group) == 1).all(), "nonexclusive labels"
        )
        check(np.array_equal(sum(out[k] for k in group), x), "nonadditive")
    return out


def annotate(summary, terms, masks, sl=slice(None)):
    """Descriptive conditional rates. Intervals retain the full denominator."""
    for name, row in summary.items():
        m = masks[name].reshape(-1, 32)[:, sl]
        values = terms[name].reshape(-1, 32)[:, sl]
        count = int(m.sum())
        conditional = float(values[m].mean()) if count else None
        check(abs(row["mean"] - float(values.mean())) < 1e-11, "wrong denominator")
        row.update(tokens=count, weight=float(m.mean()), conditional=conditional)
    for group in PARTITIONS:
        check(
            abs(sum(summary[k]["mean"] for k in group) - summary["all"]["mean"])
            < 1e-11,
            "nonadditive means",
        )
    return summary
