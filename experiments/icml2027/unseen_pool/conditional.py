"""Partition a normalized sparse forecast by prior occurrence in the original 16K history."""

from dataclasses import dataclass

import numpy as np

import sketch_law
from sketch_trial.addresses import columns, native_order, N
from sketch_trial.projection import require


@dataclass(frozen=True, eq=False)
class Split:
    batch: sketch_law.Batch
    new: np.ndarray
    tail: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    error: float
    clipped: int

    def probabilities(self, f):
        """Return full-history first-occurrence mass and sensitivity limits for every row."""
        b = self.batch
        require(isinstance(f, sketch_law.Forecast) and f._batch is b, "wrong list")
        require(np.all(np.isfinite(f.logz)) and np.all(f.listed >= 0)
                and np.all(f.residual >= 0) and np.max(abs(b._sum(f.listed) + f.residual - 1.)) <= 2.e-12,
                "unnormalized forecast")
        inv = np.exp(-f.logz)
        require(np.max(abs(inv * b._rest - f.residual)) <= 2.e-12,
                "wrong residual law")
        visible = b._sum(f.listed * self.new)
        mass = visible + self.tail * inv
        # Independent complementary sum over seen IDs and the remaining seen tail.
        complement = b._sum(f.listed * ~self.new) + (b._rest - self.tail) * inv
        require(np.all(np.isfinite(mass)) and np.all(mass >= 0.)
                and np.max(abs(mass + complement - 1.)) <= 2.e-12,
                "group mass does not partition the law")
        return tuple(np.minimum(a, 1.) for a in
                     (mass, visible + self.lower * inv, visible + self.upper * inv))

    def observe(self, f, first, nll):
        """Use a target mask only after forecasting. No first term for repeated targets."""
        require(first.dtype == np.bool_ and nll.dtype == np.float64 and first.shape == nll.shape
                == (self.batch.n,) and np.isfinite(nll).all() and np.all(nll >= 0.),
                "malformed observed targets")
        p, lo, hi = self.probabilities(f)
        require(np.all((lo <= p) & (p <= hi)) and np.all(lo[first] > 0.),
                "unsupported first-mention group")
        loss = np.zeros_like(nll)
        loss[first] = -np.log(p[first])
        require(np.all(loss[first] <= nll[first] + 2.e-6), "observed event outside its group")
        radius = np.zeros_like(nll)
        radius[first] = np.maximum(-np.log(lo[first]) - loss[first],
                                   np.log(hi[first]) + loss[first])
        return loss, radius


def _bounds(values):
    """Neighboring representable log probabilities enclose round-to-nearest error."""
    require(values.dtype == np.float32 and np.isfinite(values).all() and (values <= 0.).all(),
            "invalid active dictionary")
    x = values.astype(np.float64)
    lo = (np.nextafter(values, np.float32(-np.inf)).astype(np.float64) + x) / 2.
    hi = (np.nextafter(values, np.float32(np.inf)).astype(np.float64) + x) / 2.
    return np.exp(x), np.exp(lo), np.exp(np.minimum(hi, 0.))


def partition(words, trace, batch, missing):
    """Use the *full* pre-acceptance dictionary even for the 4K external search.

    The caller supplies the archived native unseen totals as an independent consistency
    check. Top-15 listed atoms have native FP64 scores. Other listed atoms are
    retrieved from preceding positions. Every unlisted atom retains its native weight.
    """
    b = batch
    require(isinstance(b, sketch_law.Batch) and b.n == N and b._top is not None and
            np.all((np.diff(b.ptr) >= 15) & (np.diff(b.ptr) <= 79)),
            "expected the ranked S list")
    require(words.dtype == np.uint32 and words.shape == (16384,)
            and missing.dtype == np.float64 and missing.shape == (N,)
            and np.isfinite(missing).all(), "wrong native trace")
    rank = columns(words, trace)
    leading, lp = native_order(trace)
    lead_rank = rank[leading[:, :15]]
    n = trace["nknown"]
    listed_rank = rank[b.words]
    new = (listed_rank < 0) | (listed_rank >= n[b._row])
    require(np.array_equal(leading[:, 0], b._top) and np.array_equal(lp[:, 0], b._high)
            and np.array_equal(leading[:, 15], b._other), "native ranking changed")
    tail = np.empty(N, np.float64)
    low, high = np.empty_like(tail), np.empty_like(tail)
    largest = 0.
    clipped = 0
    for i, count in enumerate(n):
        sl = slice(int(b.ptr[i]), int(b.ptr[i+1]))
        names = b.words[sl]
        seen_at = listed_rank[sl][~new[sl]]
        lead_new = (lead_rank[i] < 0) | (lead_rank[i] >= count)
        expected = np.sort(leading[i, :15][lead_new])
        require(np.array_equal(np.sort(names[new[sl]]), expected), "unexpected unseen candidate")
        lookup = {int(k): j for j, k in enumerate(names)}
        require(all(int(k) in lookup for k in leading[i, :15]), "missing top candidate")
        order = np.array([lookup[int(k)] for k in leading[i, :15]])
        require(np.array_equal(b.logp[sl][order], lp[i, :15]), "native score mismatch")
        active = trace["dictionary"][i, :count]
        require(np.array_equal(active[seen_at], b.logp[sl][~new[sl]].astype(np.float32)),
                "inconsistent repeated scores")
        keep = np.ones(count, np.bool_)
        keep[seen_at] = False
        p, below, above = _bounds(active)
        native_error = abs(float(1. - p.sum() - missing[i]))
        require(native_error <= 2.e-10, "different native group mass")
        # Subtract all unlisted, previously seen atoms from the native residual.
        # Widen for the admitted full-law normalization discrepancy.
        rest = b._rest[i]
        center = rest - p[keep].sum()
        floor = rest - above[keep].sum() - 2.1e-10
        ceil = rest - below[keep].sum() + 2.1e-10
        require(ceil >= 0. and floor <= rest, "no feasible unlisted group")
        tail[i] = min(rest, max(0., center))
        low[i], high[i] = max(0., floor), min(rest, ceil)
        clipped += int(tail[i] != center)
        # A second decomposition starts at native missing mass, adjusts listed
        # known scores for their precision, then removes only the leading unseen atoms.
        odds = np.exp(b.logp[sl])
        other = (missing[i] + p[seen_at].sum() - odds[~new[sl]].sum()
                 - odds[new[sl]].sum() + b._adjustment[i])
        gap = abs(other - center)
        largest = max(largest, float(gap), native_error)
        require(gap <= 2.1e-10 and low[i] <= tail[i] <= high[i], "unseen partition mismatch")
    for x in (new, tail, low, high):
        x.flags.writeable = False
    return Split(b, new, tail, low, high, largest, clipped)
