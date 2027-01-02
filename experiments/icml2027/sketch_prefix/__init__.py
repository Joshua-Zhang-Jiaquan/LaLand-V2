"""Challenge suffix isolation of a frozen bounded correction without target columns."""

from hashlib import sha256

import numpy as np

from sketch_law import predict
from sketch_trial.addresses import N, POLICIES, columns
from sketch_trial.projection import require
from sketch_trial.training import _proposals, checksum

# Include both sides of a 32-slot decoder boundary and the final slot.
PIVOTS = (0, 1, 31, 32, 125, 254, 255)
_FIELDS = ("top_id", "top_lp", "pred", "high", "entropy")
_MAP = ("words", "first", "nknown", "dictionary", "fingerprint")
TOLERANCE = 2.e-12


def inputs(words, states, trace):
    """Extract only the inputs needed by the four predictors."""
    require(words.dtype == np.uint32 and words.ndim == 1 and len(words) > N
            and states.shape == (len(words), 640)
            and states.dtype in (np.uint16, np.float32), "invalid aligned inputs")
    slim = {key: trace[key] for key in _FIELDS + _MAP}
    columns(words, slim)
    return words, states, slim


def mutate(words, states, trace, pivot):
    """Change the accepted ID at the pivot and remove all newer evidence."""
    require(type(pivot) is int and 0 <= pivot < N, "bad pivot")
    words, states, trace = inputs(words, states, trace)
    t = len(words) - N + pivot
    n = int(trace["nknown"][pivot])
    earlier = trace["words"][:n]
    choices = np.flatnonzero(earlier != words[t])
    require(len(choices) > 0, "a distinct earlier ID is required")
    w, h = words.copy(), states.copy()
    w[t:] = earlier[choices[0]]
    h[t + 1:] = states[t]
    other = {k: trace[k].copy() for k in _FIELDS + ("nknown",)}
    for v in other.values():
        v[pivot + 1:] = v[pivot]
    # The new suffix introduces no words. All formerly future-only columns vanish.
    table = trace["dictionary"][:, :n].copy()
    table[pivot + 1:] = table[pivot]
    other.update(words=earlier.copy(), first=trace["first"][:n].copy(), dictionary=table,
                 fingerprint=sha256(w.astype("<u4", copy=False).tobytes()).hexdigest())
    require(w[t] != words[t], "unchanged acceptance")
    columns(w, other)
    return w, h, other


def forecasts(words, states, trace, transform, weights):
    """No labels or per-target scores are available to the reader."""
    require(set(weights) == set(POLICIES), "missing head")
    for theta in weights.values():
        checksum(theta)
    args = inputs(words, states, trace)
    proposals, _ = _proposals(*args, transform, POLICIES, weights["S"], False)
    return {k: (q, predict(q.batch, weights[k])) for k, q in proposals.items()}


def compare(left, right, pivot):
    """Check all outputs through prediction pivot, inclusive."""
    require(type(pivot) is int and 0 <= pivot < N and set(left) == set(right) == set(POLICIES),
            "bad comparison")
    end = pivot + 1
    worst = 0.
    for k in POLICIES:
        (a, f), (b, g) = left[k], right[k]
        m = int(a.batch.ptr[end])

        def exact(x, y, count, field):
            require(x.dtype == y.dtype and np.array_equal(x[:count], y[:count]),
                    f"{k} changed {field} before acceptance")

        exact(a.batch.ptr, b.batch.ptr, end + 1, "offsets")
        for field in ("words", "logp", "X"):
            exact(getattr(a.batch, field), getattr(b.batch, field), m, field)
        exact(a.representative, b.representative, m, "representative")
        for field in ("reserved", "postings", "unique", "supported"):
            exact(getattr(a, field), getattr(b, field), end, field)
        exact(f.pred, g.pred, end, "winner")
        for field in ("listed", "delta", "residual", "logz", "scale", "adjustment"):
            length = m if field in ("listed", "delta") else end
            x, y = getattr(f, field)[:length], getattr(g, field)[:length]
            require(x.shape == y.shape, "different forecast shape")
            error = float(np.max(np.abs(x - y)))
            require(error <= TOLERANCE, f"{k} changed {field} before acceptance")
            worst = max(worst, error)
    return worst


def audit(words, states, trace, transform, weights, *, pivots=PIVOTS):
    """Return aggregate checks. A forecast is counted once per checked pivot."""
    require(type(pivots) is tuple and pivots and all(type(v) is int and 0 <= v < N for v in pivots)
            and tuple(sorted(set(pivots))) == pivots, "expected strictly ordered pivots")
    reference = forecasts(words, states, trace, transform, weights)
    worst = 0.
    for pivot in pivots:
        changed = mutate(words, states, trace, pivot)
        other = forecasts(*changed, transform, weights)
        worst = max(worst, compare(reference, other, pivot))
    return dict(mutations=len(pivots), comparisons=len(POLICIES)*sum(v + 1 for v in pivots),
                maximum_error=worst)
