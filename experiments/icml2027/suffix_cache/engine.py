"""Conditional continuation probabilities from a bounded, causal token index."""

from collections import Counter
from math import log
import numpy as np

N = 256
HORIZONS = (4096, 16384, 65536)
LN2 = log(2.0)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def winners(row):
    check(isinstance(row, tuple) and len(row) <= 4, "candidate count")
    for a, b in zip(row, row[1:]):
        check(a[0] > b[0], "posting order")
    if not row:
        return ()
    best = max(t[2] for t in row)
    check(all(4 <= t[2] <= 16 for t in row), "invalid match")
    return tuple(t for t in row if t[2] == best)


def distribution(ties):
    """Sparse component alone. The empty tuple means both experts agree on P."""
    return tuple((k, n / len(ties)) for k, n in Counter(t[1] for t in ties).items())


def mix(log_p, log_q, prior):
    # Center on the larger log weight to avoid subtracting two large odds.
    if prior > 0:
        return float(np.logaddexp(log_p - prior, log_q) - np.logaddexp(-prior, 0.0))
    return float(np.logaddexp(log_p, log_q + prior) - np.logaddexp(0.0, prior))


def score(base, observed, rows):
    """Score then update. Each block of 256 starts at a half prior."""
    p = np.asarray(base)
    check(
        p.shape == (N,)
        and p.dtype == np.float64
        and np.isfinite(p).all()
        and p.min() >= 0
        and len(observed) == N
        and len(rows) == N,
        "invalid score inputs",
    )
    loss = np.empty((3, N), dtype=np.float64)
    prior = 0.0
    for k, row in enumerate(rows):
        lp = -float(p[k])
        choices = distribution(winners(row))
        if not choices:
            loss[:, k] = p[k]
            continue
        check(abs(sum(x[1] for x in choices) - 1) < 1e-14, "sparse normalization")
        support = dict(choices).get(int(observed[k]))
        lq = lp - LN2 if support is None else mix(lp, log(support), 0.0)
        loss[:, k] = (-lq, -mix(lp, lq, 0.0), -mix(lp, lq, prior))
        prior += lq - lp
    check(np.isfinite(loss).all() and loss.min() >= -1e-12, "invalid probability")
    expected = -mix(-p.sum(), -loss[0].sum(), 0.0)
    gap = abs(loss[2].sum() - expected)
    check(
        gap < 1e-9 and loss[2].sum() <= min(loss[0].sum(), p.sum()) + LN2 + 1e-9,
        "predictive product mismatch",
    )
    return loss, gap


def collect(ids):
    from .index import Index

    seq = np.asarray(ids)
    check(
        seq.ndim == 1
        and len(seq) in HORIZONS
        and seq.dtype.kind in "iu"
        and int(seq.min()) >= 0
        and int(seq.max()) < 248070,
        "cache IDs",
    )
    engine = Index(len(seq))
    rows = []
    for t, token in enumerate(seq.tolist()):
        if t >= len(seq) - N:
            check(t == engine.position, "shifted prefix")
            row = engine.lookup()
            check(
                all(
                    k < t
                    and k >= m
                    and token_id == seq[k]
                    and np.array_equal(seq[t - m : t], seq[k - m : k])
                    for k, token_id, m in row
                ),
                "future or mismatched successor",
            )
            rows.append(row)
        engine.append(token)
    return rows


def census(records, width, y):
    """Counts for a suffix. No outcome statistic participates in lookup."""
    stats = Counter()
    correct = np.zeros(N, dtype=bool)
    for i, row in enumerate(records):
        t = width - N + i
        selected = winners(row)
        stats["candidates"] += len(row)
        stats["ties_kept"] += len(selected)
        stats["active"] += int(bool(row))
        stats["four_candidates"] += int(len(row) == 4)
        stats["multiple_winners"] += int(len(selected) > 1)
        stats["distinct_successors"] += len(distribution(selected))
        if not row:
            continue
        stats["matched_tokens"] += selected[0][2]
        stats["maximal_matches"] += int(selected[0][2] == 16)
        stats["age_sum"] += sum(t - k for k, _, _ in selected)
        stats["age_over_16k"] += sum(t - k > 16384 for k, _, _ in selected)
        stats["age_over_4k"] += sum(t - k > 4096 for k, _, _ in selected)
        stats["correct"] += int(any(s == y[i] for _, s, _ in selected))
        stats["older_used"] += int(any(k < width - 16384 for k, _, _ in selected))
        correct[i] = any(k < width - 16384 and s == y[i] for k, s, _ in selected)
    return stats, correct
