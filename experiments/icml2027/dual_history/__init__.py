"""One causal posting lookup, two horizons and two scalar evidence updates."""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p

from suffix_cache.engine import distribution, winners, check

LN2 = log(2.0)
EMPTY = float("-inf")


def logsum(logs):
    """Stable finite log-sum-exp with exact support for an empty sparse term."""
    logs = tuple(logs)
    m = max(logs, default=EMPTY)
    if m == EMPTY:
        return EMPTY
    return m + log(fsum(exp(v - m) for v in logs))


def crop(row, start):
    """A posting can stay only if its entire four-token key stays too.

    A removed posting is older than any retained posting, so restricting
    the latest four never requires a fifth candidate. Match extensions
    can cross the left edge even if the four-token key survives.
    """
    check(type(start) is int and start >= 0, "bad crop")
    winners(row)
    check(
        all(type(p) is int and p >= n and type(y) is int and y >= 0 for p, y, n in row),
        "bad posting",
    )
    return tuple((p - start, y, min(n, p - start)) for p, y, n in row if p >= start + 4)


@dataclass(frozen=True)
class Mixture:
    """Neural probability coefficient and sparse increments, in natural log."""

    neural: float
    extra: tuple

    def loss(self, token, base):
        check(
            type(token) is int and token >= 0 and isfinite(base) and base >= 0,
            "bad token score",
        )
        ll = logsum((self.neural - base, dict(self.extra).get(token, EMPTY)))
        check(isfinite(ll) and ll <= 1e-12, "inconsistent probability")
        return max(0.0, -ll)


def combine(logmass, postings):
    """Mix P, Q_buffer and Q_full. Q is P on a miss and (P+R)/2 on a hit."""
    # Subtract the maximum before normalizing so small ratios survive
    # cancellation when past evidence is very large.
    peak = max(logmass)
    centered = [x - peak for x in logmass]
    neural = [centered[0]]
    sparse = {}
    for weight, r in zip(centered[1:], postings, strict=True):
        neural.append(weight - LN2 if r else weight)
        for y, prob in r:
            sparse.setdefault(y, []).append(weight - LN2 + log(prob))
    norm = logsum(centered)
    return Mixture(
        logsum(neural) - norm,
        tuple((k, logsum(v) - norm) for k, v in sorted(sparse.items())),
    )


@dataclass(frozen=True)
class Prediction:
    dynamic: Mixture
    static: Mixture
    prior: tuple
    components: tuple

    def observe(self, token, base):
        """The only place that consumes the current label and neural score."""
        dynamic = self.dynamic.loss(token, base)
        static = self.static.loss(token, base)
        after = []
        for prior, items in zip(self.prior, self.components, strict=True):
            if not items:
                after.append(prior)
                continue
            hits = dict(items).get(token)
            delta = logsum((0.0, log(hits) + base)) - LN2 if hits else -LN2
            after.append(prior + delta)
        return State(*after), dynamic, static


@dataclass(frozen=True)
class State:
    buffered: float = 0.0
    full: float = 0.0

    def __post_init__(self):
        check(isfinite(self.buffered) and isfinite(self.full), "nonfinite evidence")

    def predict(self, row, start):
        """Form two predictive distributions before observing a new token."""
        narrow = crop(row, start)
        components = tuple(distribution(winners(x)) for x in (narrow, row))
        a, b = self.buffered, self.full
        # The two child marginals are each (P_product + Q_product)/2.
        # Weighting them by their product evidence gives 2 : exp(a) : exp(b).
        dynamic = combine((LN2, a, b), components)

        # Reset only the outer horizon prior for the equal-length control.
        # Avoid subtracting two large values to compute log sigmoid.
        def log_sigmoid(x):
            return min(x, 0.0) - log1p(exp(-abs(x)))

        p = logsum((log_sigmoid(-a), log_sigmoid(-b)))
        static = combine((p, log_sigmoid(a), log_sigmoid(b)), components)
        return Prediction(dynamic, static, (a, b), components)


class Reader:
    """Reference online interface. The left boundary stays fixed during a suffix."""

    def __init__(self, prefix, start, targets):
        from suffix_cache.index import Index

        check(type(start) is int and 0 <= start <= len(prefix) - 4, "bad prefix crop")
        check(type(targets) is int and targets > 0, "bad target length")
        self.index = Index(max(16, len(prefix) + targets))
        for token in prefix:
            self.index.append(token)
        self.remaining = targets
        self.start = start
        self.state = State()
        self.pending = None

    def predict(self):
        check(self.remaining > 0, "episode complete")
        if self.pending is None:
            self.pending = self.state.predict(self.index.lookup(), self.start)
        return self.pending

    def observe(self, token, base):
        check(self.pending is not None, "need prediction before update")
        next_state, dyn, static = self.pending.observe(token, base)
        self.index.append(token)
        self.state = next_state
        self.pending = None
        self.remaining -= 1
        return dyn, static
