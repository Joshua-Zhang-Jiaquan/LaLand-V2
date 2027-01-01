"""KL projection of a sparse posterior with bounded excess loss on every span."""

from dataclasses import dataclass
from math import expm1, isfinite, log, log1p

from dual_history import EMPTY, logsum
from history_guard import CAP
from interval_copy import Probability
from mass_floor.reader import State, combine, deficit, unbounded
from suffix_cache.engine import check

STOP = 1e-12
EPS = 2e-12


def _weights(prob):
    """The neural component has key None. All masses are stored as natural logs."""
    check(
        isinstance(prob, Probability)
        and len(prob.extra) <= 4
        and all(type(i) is int and i >= 0 for i, _ in prob.extra),
        "invalid sparse components",
    )
    w = dict(prob.extra)
    check(len(w) == len(prob.extra), "merge duplicate successors first")
    w[None] = prob.neural
    check(
        all(isfinite(p) and p <= EPS for p in w.values())
        and abs(logsum(w.values())) <= EPS,
        "unnormalized distribution",
    )
    return w


def _solve(b, u, v):
    """Remove violated components until all free weights are feasible."""
    floor = log1p(-v)
    fixed = {}
    keys = [None, *sorted((b.keys() | u.keys()) - {None})]
    free = keys.copy()
    while free:
        # Write 1 - sum_fixed(floor * b) without subtracting nearly equal numbers.
        available = logsum((log(v), floor + logsum(b.get(k, EMPTY) for k in free)))
        total = logsum(u.get(k, EMPTY) for k in free)
        check(isfinite(total), "no remaining posterior mass")
        multiplier = min(0.0, available - total) if fixed else 0.0
        violated = [
            k for k in free if multiplier + u.get(k, EMPTY) < floor + b.get(k, EMPTY)
        ]
        if not violated:
            fixed.update((k, multiplier + u[k]) for k in free)
            return Probability(
                fixed[None], tuple((k, fixed[k]) for k in keys[1:])
            ), len(keys) - len(free)
        for k in violated:
            fixed[k] = floor + b[k]
            free.remove(k)
    raise ValueError("inconsistent component floors")


def project(near, target, allowance, *, line=False):
    """Return the forecast and number of strictly clipped components or line clips."""
    check(
        type(allowance) in (int, float)
        and 0 <= allowance <= CAP
        and type(line) is bool,
        "invalid posterior constraint",
    )
    b, u = _weights(near), _weights(target)
    check(len(b.keys() | u.keys()) <= 5, "not one four-posting lookup")
    if allowance <= STOP or near == target:
        return near, 0
    v = -expm1(-allowance) / 2
    if line:
        gap = deficit(near, target)
        if gap <= v:
            return target, 0
        weight = v / gap
        result, clipped = combine(near, target, log1p(-weight), log(weight)), 1
    else:
        result, clipped = _solve(b, u, v)
    weights = _weights(result)
    check(
        all(weights.get(k, EMPTY) >= log1p(-v) + p - EPS for k, p in b.items()),
        "violated component floor",
    )
    return result, clipped


def _gain(near, result, token, cost):
    """Center the two log probabilities before subtraction, including on rare IDs."""
    x, y = (dict(p.extra).get(token, EMPTY) for p in (near, result))
    anchor = max(x, y, -cost)
    delta = -cost - anchor
    return logsum((result.neural + delta, y - anchor)) - logsum(
        (near.neural + delta, x - anchor)
    )


@dataclass(frozen=True)
class Forecast:
    prior: object
    child: object
    target: Probability
    distribution: Probability
    constraints: int

    def observe(self, token, neural_loss):
        """Read the observed target only after the projected forecast is fixed."""
        state, _, _, _ = self.child.observe(token, neural_loss)
        loss = self.distribution.loss(token, neural_loss)
        gain = _gain(self.child.buffered, self.distribution, token, neural_loss)
        s = self.prior.allowance
        check(isfinite(gain) and gain >= -s - EPS, "unsafe realized loss")
        updated = min(CAP, max(0.0, s + gain))
        return Reader(state, updated, self.prior.line), loss


@dataclass(frozen=True)
class Reader:
    # The two child odds come from the unchanged causal scorer. Its original
    # component-floor allowance is retained only for the matched control.
    state: State = State()
    allowance: float = CAP
    line: bool = False

    def predict(self, postings, cut):
        """One causal lookup supplies both views, counted in the same coordinate system."""
        q = self.state.predict(postings, cut)
        target = unbounded(q)
        result, fixed = project(q.buffered, target, self.allowance, line=self.line)
        return Forecast(self, q, target, result, fixed)
