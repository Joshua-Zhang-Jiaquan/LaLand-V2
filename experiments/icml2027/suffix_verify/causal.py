"""Append-only 4-gram postings and joint-likelihood audit on one fixed crop."""

from collections import defaultdict

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class History:
    """Store all observed successors. Rank only the newest four for an exact key."""

    def __init__(self):
        self.seen = []
        self.positions = defaultdict(list)

    def observe(self, token):
        i = len(self.seen)
        if i >= 4:
            self.positions[tuple(self.seen[-4:])].append(i)
        self.seen.append(int(token))

    def predict(self):
        """Return winning successor IDs with multiplicity, before reading a label."""
        seq = self.seen
        found = self.positions.get(tuple(seq[-4:]), ())[-4:]
        if not found:
            return ()
        require(all(4 <= i < len(seq) for i in found), "unobserved continuation")
        # Shorten the query until some shortlisted source suffix matches.
        for length in range(min(len(seq), 16), 3, -1):
            suffix = seq[-length:]
            votes = tuple(seq[i] for i in found if i >= length and seq[i-length:i] == suffix)
            if votes:
                return votes
        raise ValueError("inconsistent postings")


def trace(document, size=256):
    """No access to a target until after the candidate set has been frozen."""
    require(0 < size <= len(document), "bad crop")
    cut = len(document) - size
    state = History()
    for t in document[:cut]:
        state.observe(t)
    result = []
    for index in range(cut, len(document)):
        result.append(state.predict())
        state.observe(document[index])
    return result


def continuations(documents):
    require(documents.ndim == 2 and documents.shape[1] in (4096, 16384), "wrong crop")
    active = np.zeros((len(documents), 256), dtype=bool)
    probability = np.zeros_like(active, dtype=np.float64)
    for i, doc in enumerate(documents):
        votes = trace(doc.tolist())
        for j, selected in enumerate(votes):
            if selected:
                active[i, j] = True
                probability[i, j] = selected.count(doc[j - 256]) / len(selected)
    return active, probability


def marginal(base, active, probability):
    """Compute predictive losses by differencing consecutive prefix log marginals."""
    require(
        base.shape == active.shape == probability.shape and active.dtype == np.bool_
        and np.isfinite(base).all() and (base >= 0).all()
        and ((0 <= probability) & (probability <= active)).all(),
        "invalid probabilities or labels",
    )
    lp = -base.astype(np.longdouble)
    half = np.log(np.longdouble(2))
    lr = np.full_like(lp, -np.inf)
    np.log(probability.astype(np.longdouble), where=probability > 0, out=lr)
    lq = np.where(active, np.logaddexp(lp, lr) - half, lp)
    static = np.logaddexp(lp, lq) - half
    # The odds restart exactly once per document. A prefix with zero observations
    # has unit probability. No block-level reset occurs at the internal boundaries.
    a, b = lp.cumsum(-1), lq.cumsum(-1)
    joint = np.logaddexp(a, b) - half
    post = np.diff(joint, axis=-1, prepend=np.longdouble(0))
    # Cross-check every step by normalizing just the two masses BEFORE its label.
    odds = np.zeros_like(lp)
    odds[..., 1:] = (b - a)[..., :-1]
    causal = np.logaddexp(lp, lq + odds) - np.logaddexp(0, odds)
    require(np.allclose(post, causal, rtol=0, atol=1e-11), "noncausal predictive loss")
    loss = -np.stack([lq, static, post], axis=-2).astype(np.float64)
    loss = np.where(active[..., None, :], loss, base[..., None, :])
    total = loss[..., 2, :].sum(-1)
    best = np.minimum(base.sum(-1), loss[..., 0, :].sum(-1))
    require(
        np.isfinite(loss).all() and (loss >= -1e-11).all()
        and np.allclose(total, -joint[..., -1], rtol=0, atol=1e-10)
        and ((total >= best - 1e-10) & (total <= best + half + 1e-10)).all(),
        "mixture bound or joint likelihood failed",
    )
    return tuple(loss[..., i, :] for i in range(3))
