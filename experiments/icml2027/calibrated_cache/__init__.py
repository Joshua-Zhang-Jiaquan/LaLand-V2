"""Streaming neural interpolation with separate weights and no retained posting IDs."""

from collections import Counter
from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p

from backoff_state import EMPTY, empirical, token
from copy_path import _sum, _winners, require

FRACTIONS = (0., 1/32, 1/2, 15/16)
_ZERO = (0.,)*4


@dataclass(frozen=True, slots=True)
class Distribution:
    """Short interpolation can expose twelve distinct sparse IDs."""

    base: float
    atoms: tuple

    def __post_init__(self):
        require(1/16-1e-14 <= self.base <= 1. and len(self.atoms) <= 12
                and len(dict(self.atoms)) == len(self.atoms)
                and all(0. <= p <= 1. for _,p in self.atoms)
                and abs(self.base+fsum(dict(self.atoms).values())-1) < 1e-13,
                "bad sparse probabilities")

    def loss(self, y, native_nll):
        require(isinstance(native_nll, float) and isfinite(native_nll) and native_nll >= 0.,
                "invalid neural NLL")
        extra = dict(self.atoms).get(token(y),0.)
        value = _sum(log(self.base)-float(native_nll), log(extra) if extra else -float("inf"))
        require(isfinite(value) and value <= 1e-12, "invalid predictive probability")
        return max(0., -value)


def _distribution(histogram, rate):
    return Distribution(1.-rate, tuple((y, rate*r) for y,r in histogram))


def _histogram(exact, short, position):
    choices = _winners(exact, position)
    if choices:
        require(short == EMPTY, "closed short gate")
        counts = Counter(y for _,y in choices)
        return 0, tuple((y, n/len(choices)) for y,n in sorted(counts.items()))
    pooled = {}
    for row, h in zip(short, empirical(short, position), strict=True):
        if not row:
            continue
        n, d = len(row), len(h)
        share = n/(n+d) if pooled else 1.
        pooled = {y: (1.-share)*r for y,r in pooled.items()}
        for y,r in h:
            pooled[y] = pooled.get(y, 0.) + share*r
    return (1 if pooled else None), tuple(sorted(pooled.items()))


@dataclass(frozen=True, slots=True)
class State:
    """Eight max-centered log weights. Start once per 256-ID suffix."""

    exact: tuple = _ZERO
    short: tuple = _ZERO
    step: int = 0

    def __post_init__(self):
        require(type(self.step) is int and 0 <= self.step <= 256, "invalid step")
        for v in (self.exact, self.short):
            require(type(v) is tuple and len(v) == 4 and max(v) == 0.
                    and all(type(x) is float and isfinite(x) for x in v)
                    and (self.step or v == _ZERO), "invalid prior")

    def predict(self, exact, group, position):
        """Accept only current postings. No outcome or neural score enters here."""
        require(self.step < 256, "suffix exhausted")
        gate, r = _histogram(exact, group, position)
        if gate is None:
            return Forecast(self, None, (), Distribution(1., ()))
        weights = [exp(x) for x in (self.exact if gate == 0 else self.short)]
        rate = fsum(m*f for m,f in zip(weights, FRACTIONS, strict=True))/fsum(weights)
        return Forecast(self, gate, r, _distribution(r, rate))


@dataclass(frozen=True, slots=True)
class Forecast:
    prior: State
    gate: int | None
    histogram: tuple
    predictive: Distribution

    @property
    def base(self):
        return self.predictive.base

    @property
    def atoms(self):
        return self.predictive.atoms

    def loss(self, y, native_nll):
        """Read one probability without updating. Native includes the trained pointer."""
        return self.predictive.loss(y, native_nll)

    def constant(self, y, native_nll):
        if self.gate is None:
            return self.loss(y, native_nll)
        return _distribution(self.histogram, (.5,1/32)[self.gate]).loss(y, native_nll)

    def observe(self, y, native_nll):
        """Score, then use the accepted ID to update just the active gate."""
        value = self.loss(y, native_nll)
        logs = [self.prior.exact, self.prior.short]
        if self.gate is not None:
            r = dict(self.histogram).get(token(y), 0.)
            new = []
            for x,f in zip(logs[self.gate], FRACTIONS, strict=True):
                # Cancel the common native score before updating, including on misses.
                gain = log1p(-f)
                if r and f:
                    gain = _sum(gain, float(native_nll)+log(f*r))
                new.append(x+gain)
            peak = max(new)
            logs[self.gate] = tuple(x-peak for x in new)
        return value, State(*logs, self.prior.step+1)
