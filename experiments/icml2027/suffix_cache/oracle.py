"""Direct causal scan and marginal-likelihood reference for the suffix cache.

This deliberately rescans the visible crop for each target. It is independent
of the posting index and unsuitable for measuring online lookup cost.
"""

from math import log

import numpy as np


def _scan(prefix):
    """Return every eligible posting among the latest four, before reranking."""
    # The last visible token is a possible successor, never the end of a
    # matching key. A successor at index 4 has exactly four preceding tokens.
    where = 4 + np.flatnonzero(prefix[3:-1] == prefix[-1])
    for offset in (2, 3, 4):
        where = where[prefix[where - offset] == prefix[-offset]]
    row = []
    for pos in where[:-5:-1].tolist():
        length = 4
        while length < min(16, pos) and prefix[pos - length - 1] == prefix[-length - 1]:
            length += 1
        row.append((pos, int(prefix[pos]), length))
    return tuple(row)


def _losses(base, rows, observed):
    # Calculate Q and the two mixtures as interpolations of P and the
    # empirical continuation distribution R. Only the weight of R varies.
    log_r = np.full(256, -np.inf)
    active = np.zeros(256, dtype=bool)
    for i, row in enumerate(rows):
        if row:
            active[i] = True
            best = max(length for _, _, length in row)
            tied = [token for _, token, length in row if length == best]
            count = tied.count(int(observed[i]))
            if count:
                log_r[i] = log(count / len(tied))

    # Q/P = (1 + R/P)/2 when active, and 1 on abstention. Accumulate
    # relative evidence, never subtract large cumulative episode losses.
    delta = np.logaddexp(0.0, log_r + base) - log(2)
    # If both experts are nearly certain, form the small difference from
    # one with expm1 so cancellation cannot create a negative NLL.
    near = (log_r == 0.0) & (base < 1.0)
    offset = np.expm1(-base[near])
    delta[near] = base[near] + np.log1p(0.5 * offset)
    delta[~active] = 0.0
    prior = np.zeros(256)
    # A positive overflow leaves Q dominant. The maximum subsequent loss
    # of evidence is only 255 log(2), since Q always assigns at least P/2.
    with np.errstate(over="ignore"):
        prior[1:] = np.cumsum(delta[:-1])
    log_q_weight = -np.logaddexp(0.0, -prior)
    log_p_weight = -np.logaddexp(0.0, prior)
    # Expert Q uses R with weight 1/2, static P/Q with 1/4, and causal
    # P/Q with half of the current posterior weight on Q.
    result = np.empty((3, 256))
    result[0] = log(2) - np.logaddexp(-base, log_r)
    result[1] = -np.logaddexp(log(0.75) - base, log(0.25) + log_r)
    result[2] = -np.logaddexp(
        np.logaddexp(log_p_weight, log_q_weight - log(2)) - base,
        log_q_weight - log(2) + log_r,
    )
    result[0, near] = -np.log1p(0.5 * offset)
    result[1, near] = -np.log1p(0.75 * offset)
    result[2, near] = -np.log1p((1 - 0.5 * np.exp(log_q_weight[near])) * offset)
    same = ~active | (log_r == -base)
    result[:, same] = base[same]
    return result


def audit(ids, base):
    """Return all posting tuples and FP64 NLLs for Q, static and posterior P/Q."""
    ids, base = np.asarray(ids), np.asarray(base)
    if (ids.ndim != 1 or ids.size not in (4096, 16384, 65536)
            or ids.dtype.kind not in "iu" or ids.min() < 0):
        raise ValueError("expected a complete crop of nonnegative integer IDs")
    if (base.shape != (256,) or base.dtype.kind != "f" or base.itemsize != 8
            or not np.isfinite(base).all() or base.min() < 0):
        raise ValueError("expected 256 finite nonnegative FP64 NLLs")
    rows = [_scan(ids[:pos]) for pos in range(ids.size - 256, ids.size)]
    return rows, _losses(base, rows, ids[-256:])
