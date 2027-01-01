"""Mix two causal sparse histories using their componentwise overlap."""

from dataclasses import dataclass
from math import exp, expm1, isfinite, log, log1p

from dual_history import crop, logsum
from history_guard import CAP
from interval_copy import Probability, UPPER, _evidence
from suffix_cache.engine import check, distribution, winners
from suffix_cache.index import Index

RULES = ("proposal", "cap", "half")
ALL = ("buffer", "full", "uncapped", *RULES)


def deficit(buffer, full):
    """The smallest d certifiable componentwise for F >= (1 - d) B."""
    other = dict(full.extra)
    shift = min(0.0, full.neural - buffer.neural)
    for k, v in buffer.extra:
        if k not in other:
            return 1.0
        shift = min(shift, other[k] - v)
    return -expm1(shift)


def _sigmoid(z):
    e = exp(-abs(z))
    return (e if z < 0 else 1.0) / (1.0 + e)


def _posterior_change(local, distant, state):
    """Return local copy posterior p and q - p before halving for neural mixing."""
    a, b = state.near, state.far
    p = _sigmoid(a) if local else 0.0
    if not local or not distant:
        return p, (_sigmoid(b) if distant else 0.0) - p
    # Even when both sigmoid values round to one the difference can control
    # the next sparse weight. Only exponentiate nonpositive arguments.
    if a > b:
        return p, p * _sigmoid(-b) * expm1(b - a)
    return p, -_sigmoid(b) * _sigmoid(-a) * expm1(a - b)


def _posterior_deficit(local, distant, state, near, far):
    p, delta = _posterior_change(local, distant, state)
    gap = max(0.0, delta / (2.0 - p))
    if not local:
        return gap
    votes = dict(distant)
    a, b = state.near, state.far
    # When a successor gets the same fraction of each vote, compute
    # 1 - sigmoid(b)/sigmoid(a) without subtracting saturated coefficients.
    same = -_sigmoid(-b) * expm1(b - a) if b < a else 0.0
    m, n = dict(near.extra), dict(far.extra)
    for token, vote in local:
        if token not in votes:
            return 1.0
        if votes[token] == vote:
            gap = max(gap, same)
        elif n[token] < m[token]:
            gap = max(gap, -expm1(n[token] - m[token]))
    return gap


def _relative_log(prediction, token, base, fallback):
    """Compute log(F/B) before rounding B and F separately near equality."""
    if abs(fallback) > 0.5:
        return fallback
    p, delta = _posterior_change(prediction.local, prediction.distant, prediction.prior)
    left = dict(prediction.local).get(token, 0.0)
    right = dict(prediction.distant).get(token, 0.0)
    if left == right == 0.0:
        return log1p(-delta / (2.0 - p))
    # 2(F-B) = (q-p)(v_B-P) + q(v_F-v_B). A small P is safe unless
    # the denominator is also tiny, when the log-domain fallback is better.
    neural = exp(-base)
    scale = (2.0 - p) * neural + p * left
    if scale < 1e-280:
        return fallback
    q = _sigmoid(prediction.prior.far) if prediction.distant else 0.0
    change = (delta * (left - neural) + q * (right - left)) / scale
    return log1p(change) if -0.5 < change < 0.75 else fallback


def combine(b, f, near, far):
    """Inputs near and far are log weights. Both children share the same projection."""
    if b == f or far == float("-inf"):
        return b
    if near == float("-inf"):
        return f
    pending = {}
    for child, offset in ((b, near), (f, far)):
        for y, mass in child.extra:
            pending.setdefault(y, []).append(offset + mass)
    return Probability(
        logsum((b.neural + near, f.neural + far)),
        tuple((k, logsum(v)) for k, v in sorted(pending.items())),
    )


def fraction(gap, allowance, rule):
    h = -expm1(-allowance)
    if rule == "cap":
        return h
    if rule == "half":
        return h / 2
    if rule != "proposal":
        raise ValueError("unknown mixture")
    return 1.0 if gap <= h / 2 else h / (2 * gap)


def advance(allowance, alpha, relative):
    """Stable log(1 + alpha * (F/B - 1)), even after many misses."""
    if alpha == 0.0:
        gain = 0.0
    elif alpha == 1.0:
        gain = relative
    elif relative > 30:
        gain = logsum((log1p(-alpha), log(alpha) + relative))
    else:
        gain = log1p(alpha * expm1(relative))
    check(isfinite(gain) and gain + allowance >= -2e-12, "relative loss breached floor")
    return min(CAP, max(0.0, allowance + gain))


@dataclass(frozen=True)
class State:
    near: float = 0.0
    far: float = 0.0
    logit: float = UPPER

    @property
    def allowance(self):
        return min(CAP, log1p(exp(self.logit)))

    def __post_init__(self):
        check(
            isfinite(self.near) and isfinite(self.far) and self.logit <= UPPER,
            "invalid state",
        )

    def predict(self, row, cut, rule="proposal"):
        a, b = (distribution(winners(r)) for r in (crop(row, cut), row))
        u = Probability().mix(a, self.near)
        v = Probability().mix(b, self.far)
        gap = _posterior_deficit(a, b, self, u, v)
        alpha = fraction(gap, self.allowance, rule)
        # The cap-only control can retain tiny odds that matter on a later hit.
        if rule == "cap":
            l = -log1p(exp(self.logit))
            forecast = combine(u, v, l, l + self.logit)
        else:
            forecast = combine(
                u,
                v,
                log1p(-alpha) if alpha < 1 else float("-inf"),
                log(alpha) if alpha > 0 else float("-inf"),
            )
        check(
            len(forecast.extra) <= 4
            and abs(logsum((forecast.neural, *(p for _, p in forecast.extra))))
            <= 2e-12,
            "invalid probabilities",
        )
        return Prediction(
            forecast.neural, forecast.extra, self, a, b, u, v, gap, alpha, rule
        )


@dataclass(frozen=True)
class Prediction(Probability):
    prior: State = State()
    local: tuple = ()
    distant: tuple = ()
    buffered: Probability = Probability()
    full: Probability = Probability()
    gap: float = 0.0
    alpha: float = 1.0
    rule: str = "proposal"

    @property
    def admitted(self):
        return self.buffered != self.full and self.alpha > 0

    def observe(self, token, base):
        nll = self.loss(token, base)
        near = self.buffered.loss(token, base)
        far = self.full.loss(token, base)
        relative = _relative_log(self, token, base, near - far)
        check(
            relative >= 0 or expm1(relative) >= -self.gap - 2e-12,
            "invalid component floor",
        )
        if self.gap <= 0.5:
            minimum = log1p(-self.gap)
            check(relative >= minimum - 2e-10, "gap certificate failed")
            relative = max(relative, minimum)
        if self.rule == "cap":
            z = min(UPPER, self.prior.logit + relative)
        else:
            s = advance(self.prior.allowance, self.alpha, relative)
            z = min(UPPER, log(expm1(s))) if s else float("-inf")
        state = State(
            self.prior.near + _evidence(self.local, token, base),
            self.prior.far + _evidence(self.distant, token, base),
            z,
        )
        return state, nll, near, far


def unbounded(prediction):
    """Uncapped control. Child sequence likelihood relative to P is (1 + exp(z))/2."""
    a, b = prediction.prior.near, prediction.prior.far
    z = (max(0, b) - max(0, a)) + (log1p(exp(-abs(b))) - log1p(exp(-abs(a)))) + UPPER
    x = log1p(exp(-abs(z)))
    return combine(
        prediction.buffered, prediction.full, min(0.0, -z) - x, min(0.0, z) - x
    )


class Reader:
    """Single index and three scalar states. The crop starts at one absolute position."""

    def __init__(self, prefix, start, targets):
        check(
            type(start) is int
            and 0 <= start <= len(prefix) - 4
            and type(targets) is int
            and 1 <= targets <= 256,
            "invalid history",
        )
        self.index = Index(max(16, len(prefix) + targets))
        for token in prefix:
            self.index.append(token)
        self.start, self.remaining = start, targets
        self.state = State()
        self.pending = None

    def predict(self):
        check(self.remaining > 0, "completed episode")
        if self.pending is None:
            self.pending = self.state.predict(self.index.lookup(), self.start)
        return self.pending

    def observe(self, token, base):
        check(self.pending is not None, "predict first")
        new, loss, _, _ = self.pending.observe(token, base)
        self.index.append(token)
        self.state, self.pending = new, None
        self.remaining -= 1
        return loss
