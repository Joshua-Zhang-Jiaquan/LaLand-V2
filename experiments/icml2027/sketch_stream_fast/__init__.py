"""Opt-in single-row specialization of sketch_stream on a single CPU thread."""

from types import SimpleNamespace

import numpy as np

from confirmation_training.binding import bind
import sketch_features
import sketch_law as law
import sketch_projection
import sketch_stream as stream
from sketch_clock import rows
from sketch_trial.projection import encode, require, signs

__all__ = ("Reader", "replay", "verify", "warm", "PHASES", "PATHS")
PHASES, PATHS = stream.PHASES, stream.PATHS
verify = stream.verify


class _One(law.Batch):
    """Only for sorted, nonempty, ranked rows created by the packer or union."""

    def __init__(self, ptr, words, logp, X, *, top, high, residual_top, residual_high):
        n = len(words)
        require(15 <= n <= 143 and ptr.shape == (2,) and ptr.dtype == np.int32
                and ptr[0] == 0 and ptr[1] == n and words.shape == logp.shape == (n,)
                and words.dtype == np.int32 and logp.dtype == np.float64
                and X.shape in ((n, 40), (n, 1)) and X.dtype == np.float32
                and top.shape == high.shape == residual_top.shape == residual_high.shape == (1,)
                and top.dtype == residual_top.dtype == np.int32
                and high.dtype == residual_high.dtype == np.float64, "wrong packed row")
        require(words[0] >= 0 and (words[1:] > words[:-1]).all() and np.isfinite(X).all()
                and np.isfinite(logp).all() and logp.max() <= 0., "invalid sorted candidates")

        self.n, self.ptr, self.words, self.logp, self.X = 1, ptr, words, logp, X
        self._row = np.zeros(n, np.int32)
        mass = self._sum(np.exp(logp))
        require(mass[0] <= 1. + law._TOL, "excess native listed mass")
        self._adjustment = np.maximum(mass - 1., 0.)
        self._scale = 1. / np.maximum(mass, 1.)
        self._rest = np.maximum(1. - mass, 0.)

        j = words.searchsorted(top[0])
        k = words.searchsorted(residual_top[0])
        require(j < n and words[j] == top[0] and logp[j] == high[0]
                and logp.max() <= max(high[0], np.float32(high[0])), "invalid native leader")
        require(residual_top[0] >= 0 and (k == n or words[k] != residual_top[0])
                and np.isfinite(residual_high[0]) and residual_high[0] <= high[0]
                and np.exp(residual_high)[0] <= self._rest[0] + law._TOL, "invalid reserved word")
        self._top, self._high = top, high
        self._other, self._other_lp = residual_top, residual_high

    def _sum(self, values):
        # Preserve NumPy's exact reduction order, including mass repair thresholds.
        return np.add.reduceat(values, self.ptr[:1])

    def _targets(self, labels, target):
        # Called only by Forecast.observe after the entire prediction is fixed.
        y = law._array(labels, np.int32, (1,), "IDs")[0]
        lp = law._array(target, np.float64, (1,), "log probabilities")
        value = lp[0]
        require(y >= 0 and np.isfinite(value) and value <= self._high[0]
                and (y != self._top[0] or value == self._high[0]), "invalid observation")
        j = self.words.searchsorted(y)
        found = j < len(self.words) and self.words[j] == y
        if found:
            require(self.logp[j] == value or self.logp[j] == np.float32(value),
                    "target disagrees with listed score")
        else:
            same = y == self._other[0]
            require(value <= self._other_lp[0] and (not same or value == self._other_lp[0]),
                    "target disagrees with residual maximum")
            used = np.exp(lp)[0] + (0. if same else np.exp(self._other_lp)[0])
            require(self._rest[0] > 0. and used <= self._rest[0] + law._TOL,
                    "unsupported residual target")
        return lp, np.array([found], np.bool_), np.array([j] if found else [], np.int32)


def _rank(b, delta):
    """Normalize, select the smallest winning ID and protect all forecast arrays."""
    logits = b.logp + delta
    q = np.exp(logits)
    z = b._rest + b._scale * b._sum(q)
    require(np.isfinite(z[0]) and z[0] > 0., "invalid normalizer")
    q *= b._scale / z
    residual = b._rest / z
    require(abs((b._sum(q) + residual)[0] - 1.) <= 1.e-12, "unnormalized row")

    # Sorted words make argmax's first tie the lowest listed ID. Compare
    # to the reserved winner after the same rounded log-scale addition.
    logits += np.log(b._scale)
    j = logits.argmax()
    word, best = b.words[j], logits[j]
    if b._rest[0] > 0.:
        other = b._other_lp[0]
        if other > best or (other == best and b._other[0] < word):
            word = b._other[0]
    pred = np.array([word], np.int32)
    logz = np.log(z)
    for a in (q, residual, logz, b._adjustment, b._scale, pred, delta):
        a.setflags(write=False)
    return law.Forecast(q, residual, logz, b._adjustment, b._scale, pred, delta, b)


def _predict(b, theta):
    # Same small C-order FP64 matvec as the frozen serial reader.
    delta = b.X.astype(np.float64, order="C") @ theta
    require(np.isfinite(delta).all(), "nonfinite linear predictor")
    delta /= law._BOUND
    np.tanh(delta, out=delta)
    delta *= law._BOUND
    return _rank(b, delta)


def _compose(gl, ll, lr):
    """Merge one sorted union. All three parts come from this single native row."""
    a, b, c = gl._batch, ll._batch, lr._batch
    require(len(a.words) <= 47 and len(b.words) <= 47 and len(c.words) <= 111,
            "invalid composition widths")
    for other in (b, c):
        require(a._top[0] == other._top[0] and a._high[0] == other._high[0]
                and a._other[0] == other._other[0] and a._other_lp[0] == other._other_lp[0],
                "different native ranking")
    # Every LL word is also in LR. Insert LR last and recheck both overlaps.
    words = np.union1d(a.words, c.words)
    n = len(words)
    g, l, r = (words.searchsorted(x.words) for x in (a, b, c))
    require(l[-1] < n and np.array_equal(words[l], b.words), "missing local lexical word")
    present = np.zeros(n, np.uint8)
    present[g] = 1
    present[l] |= 2
    present[r] |= 4
    require((present[l] >= 6).all(), "local lexical support absent from reader")
    logp = np.empty(n)
    logp[g] = a.logp
    logp[r] = c.logp
    require(np.array_equal(logp[g], a.logp) and np.array_equal(logp[l], b.logp),
            "different native score for shared ID")
    partial = logp[present != 7]
    ceiling = a._other_lp[0]
    require(((partial <= ceiling) | (partial == np.float32(ceiling))).all(),
            "omitted word exceeds reserved maximum")
    batch = _One(np.array([0, n], np.int32), words, logp, np.zeros((n, 1), np.float32),
                 top=a._top.copy(), high=a._high.copy(),
                 residual_top=a._other.copy(), residual_high=a._other_lp.copy())
    delta = np.zeros(n)
    delta[r] = lr.delta
    delta[l] -= ll.delta
    delta[g] += gl.delta
    outside = int(np.count_nonzero(np.abs(delta) > law._BOUND))
    np.clip(delta, -law._BOUND, law._BOUND, out=delta)
    combined = _rank(batch, delta)
    repair = float(combined.adjustment[0])
    return combined, dict(rows=1, listed=n, max_listed=n, clipped_entries=outside,
                          clipped_rows=int(outside > 0), adjusted_rows=int(repair > 0),
                          max_adjustment=repair, sum_adjustment=repair)


_START = np.array([0], np.intp)
_START.setflags(write=False)


def _revise(first, proposal, forecast, real, key):
    """Use only the already-probed codes in sorted candidate order."""
    require(real.shape == (1, 64) and encode(real)[0] == key,
            "feedback query does not match inserted key")
    rep = proposal.representative
    keep = rep >= 0
    if not keep.any():
        return key
    # Every representative was selected from this read. Duplicate positions
    # have the same prior code. Preserve the original FP64 reduceat order.
    chosen = rep[keep]
    order = first.positions.argsort()
    at = first.positions[order].searchsorted(chosen)
    require(at.max() < len(order), "missing representative")
    slots = order[at]
    require(np.array_equal(first.positions[slots], chosen), "missing representative")
    values = forecast.listed[keep, None] * signs(first.prior[slots])
    update = np.add.reduceat(values, _START, axis=0)
    return encode(real + .75 * update)[0]


# Use isolated function bindings. No mutation of original modules, index,
# timing callbacks, acceptance logic, target handling or bulk verification.
_propose = bind(sketch_features.propose, Batch=_One)
_rows = SimpleNamespace(Native=rows.Native, Read=rows.Read, _fetch=rows._fetch,
                        _propose=_propose, _revise=_revise)
_lexical = bind(stream._lexical, rows=_rows, predict=_predict)


class Reader(stream.Reader):
    """Same chronological interface and single shared index as the serial GR reader."""

    def __init__(self, transform, weights, *, mark=None):
        if type(transform) is stream.Transform:
            transform = sketch_projection.Transform(transform.center, transform.spread,
                                                    transform.frequency)
        super().__init__(transform, weights, mark=mark)

    forecast = bind(stream.Reader.forecast, rows=_rows, _lexical=_lexical,
                    predict=_predict, compose=_compose)


replay = bind(stream.replay, Reader=Reader)


def warm():
    """Compile pinned feature packing and shared-index libraries outside timed requests."""
    sketch_features.warm()
    with stream.Index(stream.LONG, stream.SHORT):
        pass
