"""Offline cumulative-likelihood reference for three causal suffix histories."""

import numpy as np

_N = 256
_WIDTHS = (4096, 266240, 524288)
_REAL = np.longdouble
_LOG2 = np.logaddexp(_REAL(0), _REAL(0))


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _sequence(x, sizes):
    _require(
        isinstance(x, (tuple, list, np.ndarray)) and getattr(x, "ndim", 1) and len(x) in sizes,
        "invalid sequence or length",
    )
    return x


def _int(x):
    _require(type(x) is int or isinstance(x, np.integer), "expected integer")
    return int(x)


def _token(x):
    y = _int(x)
    _require(0 <= y <= 248069, "unassigned token")
    return y


def _posting(row, limit, label):
    """Inspect observed successor positions strictly before the current one."""
    best = hits = ties = 0
    for item in _sequence(row, range(5)):
        pos, token, length = _sequence(item, (3,))
        pos, token, length = _int(pos), _token(token), _int(length)
        _require(4 <= length <= 16 and length <= pos < limit, "invalid posting or order")
        limit = pos
        if length > best:
            best, ties, hits = length, 0, 0
        if length == best:
            ties += 1
            hits += token == label
    return best, _REAL(hits) / ties if ties else _REAL(0)


def _mixture(losses, *, fixed=False):
    """NLL of a uniform prior via ratios of consecutive prefix likelihood sums."""
    # Removing a shared per-position loss leaves all posterior weights unchanged.
    common = losses.min(axis=0)
    cost = losses - common
    prior = np.zeros_like(cost)
    if not fixed:
        prior[:, 1:] = np.cumsum(cost[:, :-1], axis=1)
        prior -= prior.min(axis=0)
    before = np.logaddexp.reduce(-prior, axis=0)
    after = np.logaddexp.reduce(-prior - cost, axis=0)
    return common + (before - after)


def _child(p, longest, frequency, origin):
    # On a wrong posting retain the log(2) excess even for a huge neural NLL.
    # On a correct posting compute the mixed probability directly in log space.
    matched = frequency > 0
    expert = np.zeros((2, _N), dtype=_REAL)
    expert[0, matched] = p[matched]
    expert[1, matched] = _LOG2 - np.logaddexp(-p[matched], np.log(frequency[matched]))
    expert[1, ~matched & (longest > 0)] = _LOG2
    shift = np.where(matched, 0, p) - origin
    return shift + _mixture(expert)


def reference(rows, observed, base):
    """Return float64 NLLs in local, buffer, full, equal, global, conditional, final order.

    Each 256-row sequence is already in prefix order, relative to its own
    history. Each posting's position indexes its visible successor. The caller
    authenticates the lookup and its relation to the underlying history.
    """
    labels = [_token(v) for v in _sequence(observed, (_N,))]
    values = _sequence(base, (_N,))
    _require(
        all(type(x) in (int, float) or isinstance(x, (np.floating, np.integer)) for x in values),
        "non-numeric neural loss",
    )
    p = np.asarray(values, dtype=_REAL)
    _require(
        np.isfinite(p).all() and p.min() >= 0 and p.max() <= np.finfo(np.float64).max,
        "invalid neural NLL",
    )

    longest = np.empty((3, _N), dtype=np.int8)
    frequency = np.empty((3, _N), dtype=_REAL)
    for h, history in enumerate(_sequence(rows, (3,))):
        for i, row in enumerate(_sequence(history, (_N,))):
            longest[h, i], frequency[h, i] = _posting(row, _WIDTHS[h] - _N + i, labels[i])

    with np.errstate(under="ignore", over="raise", invalid="raise"):
        origin = np.where((frequency > 0).any(axis=0), 0, p)
        children = np.stack([_child(p, longest[h], frequency[h], origin) for h in range(3)])
        equal = _mixture(children, fixed=True)
        global_loss = _mixture(children)
        conditional = np.empty_like(p)
        bins = np.searchsorted((4, 8, 16), longest[2], side="right")
        for k in range(4):
            selected = bins == k
            if selected.any():
                conditional[selected] = _mixture(children[:, selected])
        final = _mixture(np.stack((global_loss, conditional)))
        relative = np.vstack((children, equal, global_loss, conditional, final))
        # Each child carries at least half the neural sequence mass. AM–GM
        # over each partition of a prefix gives the same floor for every mix.
        regret = np.cumsum(relative - (p - origin), axis=1)
        _require(regret.max() <= _LOG2 + 1e-9, "neural prefix regret exceeds log(2)")
        nll = relative + origin
        _require(np.isfinite(nll).all() and nll.min() >= 0, "invalid posterior")
        return np.ascontiguousarray(nll, dtype=np.float64)
