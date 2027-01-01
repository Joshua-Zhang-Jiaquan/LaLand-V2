"""One visible row, three shared cache posteriors and a two-level online mixture."""
from dataclasses import dataclass
from math import isfinite, log
from numbers import Real

from dual_history import EMPTY, LN2, Mixture, crop, logsum
from suffix_cache.engine import check, distribution, winners

NAMES = ("local", "buffer", "full", "equal", "global", "conditional", "final")
STARTS = (520192, 258048, 0)
NEURAL = Mixture(0., ())
UNIFORM = (0., 0., 0.)


def _blend(log_weights, components):
    """Sum neural coefficients and sparse increments in log space."""
    if all(m == components[0] for m in components):
        return components[0]
    top = max(log_weights)
    w = tuple(v - top for v in log_weights)
    norm = logsum(w)
    neural, extra = [], {}
    for weight, m in zip(w, components, strict=True):
        neural.append(weight + m.neural)
        for token, amount in m.extra:
            extra.setdefault(token, []).append(weight + amount)
    return Mixture(logsum(neural) - norm,
                   tuple((token, logsum(masses) - norm) for token, masses in sorted(extra.items())))


def _child(odds, choices):
    if not choices:
        return NEURAL
    q = Mixture(-LN2, tuple((k, log(p) - LN2) for k, p in choices))
    return _blend((0., odds), (NEURAL, q))


def _update(prior, forecasts, token, base):
    # Remove one common log scale before scoring. Even at a huge neural
    # loss, a token absent from every support can distinguish coefficients.
    sparse = tuple(dict(m.extra).get(token, EMPTY) for m in forecasts)
    ref = max(-base, *sparse)
    evidence = tuple(w + logsum(((-base - ref) + m.neural, s - ref))
                     for w, m, s in zip(prior, forecasts, sparse, strict=True))
    top = max(evidence)
    return tuple(x - top for x in evidence)


def _step(odds, choices, token, base):
    if not choices:
        return odds
    p = dict(choices).get(token)
    # log(Q/P) is exactly -log 2 on a wrong nonempty vote.
    change = logsum((0., base + log(p))) - LN2 if p else -LN2
    return odds + change


def _valid(vector, n):
    return (type(vector) is tuple and len(vector) == n
            and all(type(v) in (float, int) and isfinite(v) for v in vector))


@dataclass(frozen=True, slots=True)
class State:
    """Reset for every 256-token suffix. Weights are logs up to a common offset."""

    count: int = 0
    odds: tuple = UNIFORM
    global_weights: tuple = UNIFORM
    bins: tuple = (UNIFORM,) * 4
    final_weights: tuple = (0., 0.)

    def __post_init__(self):
        check(type(self.count) is int and 0 <= self.count <= 256 and _valid(self.odds, 3)
              and _valid(self.global_weights, 3) and _valid(self.final_weights, 2)
              and type(self.bins) is tuple and len(self.bins) == 4
              and all(_valid(w, 3) for w in self.bins), "invalid or nonfinite evidence")

    def predict(self, row):
        """Only visible absolute postings. No label or current neural likelihood."""
        check(self.count < 256 and type(row) is tuple and len(row) <= 4, "bad suffix or row")
        for item in row:
            check(type(item) is tuple and len(item) == 3 and all(type(v) is int for v in item),
                  "invalid posting")
            p, y, n = item
            check(4 <= n <= 16 and n <= p < 524032 + self.count and y >= 0, "invisible posting")
        votes = tuple(distribution(winners(crop(row, start))) for start in STARTS)
        longest = max((n for _, _, n in row), default=0)
        group = int(longest >= 4) + int(longest >= 8) + int(longest == 16)
        children = tuple(_child(a, v) for a, v in zip(self.odds, votes, strict=True))
        equal = _blend(UNIFORM, children)
        global_mix = _blend(self.global_weights, children)
        conditional = _blend(self.bins[group], children)
        final = _blend(self.final_weights, (global_mix, conditional))
        return Prediction(self, group, votes, (*children, equal, global_mix, conditional, final))


@dataclass(frozen=True, slots=True)
class Prediction:
    """Explicit sparse forecasts ordered as NAMES. Observation is a pure transition."""

    state: State
    bin: int
    votes: tuple
    mixtures: tuple

    def observe(self, token, base):
        """Accept a token and its neural NLL, returning (new_state, seven NLLs)."""
        check(type(token) is int and token >= 0 and isinstance(base, Real)
              and not isinstance(base, bool) and isfinite(base) and base >= 0, "invalid observation")
        base = float(base)
        s = self.state
        losses = tuple(m.loss(token, base) for m in self.mixtures)
        new_odds = tuple(_step(a, v, token, base) for a, v in zip(s.odds, self.votes, strict=True))
        children = self.mixtures[:3]
        global_weights = _update(s.global_weights, children, token, base)
        bins = list(s.bins)
        bins[self.bin] = _update(bins[self.bin], children, token, base)
        final = _update(s.final_weights, self.mixtures[4:6], token, base)
        return State(s.count + 1, new_odds, global_weights, tuple(bins), final), losses
