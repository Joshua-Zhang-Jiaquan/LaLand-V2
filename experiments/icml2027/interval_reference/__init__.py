"""Offline check of the 256-token interval-copy protocol from supplied posting rows."""

import numpy as np

N = 256
LOG2 = np.log(np.longdouble(2))
U = np.log(np.expm1(LOG2 / 4))


def _votes(row, cut, ids, stop):
    """Choose successors using prefix data alone. Keep each tied posting as one vote."""
    if len(row) > 4:
        raise ValueError("more than four postings")
    prior = stop
    full, narrow = [], []
    for item in row:
        if len(item) != 3 or not all(type(v) is int or isinstance(v, np.integer) for v in item):
            raise ValueError("invalid posting")
        p, token, length = map(int, item)
        if not (4 <= length <= min(p, 16) and token >= 0 and p < prior):
            raise ValueError("invalid match, order or position")
        if len(ids) > N and int(ids[p]) != token:
            raise ValueError("wrong successor ID")
        prior = p
        full.append((length, p, token))
        if p - cut >= 4:
            narrow.append((min(length, p - cut), token))
    local = max((n for n, _ in narrow), default=0)
    best = max((n for n, _, _ in full), default=0)
    ties = [(p, y) for n, p, y in full if n == best]
    allowed = best >= 8 and best > local and all(p < cut for p, _ in ties)
    return [y for n, y in narrow if n == local], [y for _, y in ties] if allowed else []


def _predict(loss, votes, labels, cap=None):
    """Mix the base directly with the empirical votes and compute relative evidence."""
    den = np.array([len(v) for v in votes])
    hits = np.array([v.count(y) for v, y in zip(votes, labels, strict=True)])
    support = hits > 0
    log_r = np.full(N, -np.inf, dtype=np.longdouble)
    log_r[support] = np.log(hits[support].astype(np.longdouble) / den[support])
    delta = np.where(den, np.logaddexp(0, loss + log_r) - LOG2, 0)
    cumulative = np.cumsum(np.r_[np.longdouble(0), delta])

    def mix(z):
        # Q=(base + votes)/2. The vote probability in the marginal is sigmoid(z)/2.
        w = -np.logaddexp(0, -z) - LOG2
        remain = np.log1p(-np.exp(w))
        out = -np.logaddexp(remain - loss, w + log_r)
        near = (log_r == 0) & (loss < 1)
        out[near] = -np.log1p((np.exp(remain) * np.expm1(-loss))[near])
        return np.where((den == 0) | (log_r == -loss), loss, out)

    if cap is None:
        return mix(cumulative[:-1])
    # A drawdown from the running maximum equals the capped log-odds deficit.
    # No 256-step deficit exceeds N log 2, so larger increments always erase it.
    # Bound those increments only here to avoid cancellation on giant surprises.
    s = np.cumsum(np.r_[np.longdouble(0), np.minimum(delta, N * LOG2)])
    odds = cap + (s - np.maximum.accumulate(s))
    return dict(
        capped=mix(odds[:-1]),
        uncapped=mix(cap + cumulative[:-1]),
        fixed=mix(cap),
        odds=odds,
        active=den > 0,
        hit=support,
    )


def reference(postings, cut, tokens, base):
    """Score one recipient. Supply target IDs alone or their complete history.

    Posting positions are absolute. The caller authenticates the index lookup.
    With a complete history, also check visibility and the actual successor ID.
    """
    ids, loss = np.asarray(tokens), np.asarray(base)
    if not (
        len(postings) == N
        and type(cut) is int
        and cut >= 0
        and ids.ndim == 1
        and ids.dtype.kind in "iu"
        and len(ids) >= N
        and ids.min() >= 0
        and (len(ids) == N or len(ids) >= N + cut + 4)
        and loss.shape == (N,)
        and loss.dtype == np.float64
        and np.isfinite(loss).all()
        and loss.min() >= 0
    ):
        raise ValueError("invalid episode")
    prefix = len(ids) - N
    near, far = zip(
        *(_votes(row, cut, ids, prefix + i if prefix else np.inf) for i, row in enumerate(postings))
    )
    labels = ids[-N:].tolist()
    buffered = _predict(loss.astype(np.longdouble), near, labels)
    out = _predict(buffered, far, labels, U)
    out["buffer"] = buffered
    return {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in out.items()}
