"""A causal posterior over four fixed mixtures, reset at the suffix boundary."""
from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p

from calibrated_cache import Distribution
from short_report_262 import require

RATES = (0., 1 / 128, 1 / 32, 1 / 8)
_START = (0.,) * 4
_NEG = float("-inf")


def _logsum(terms):
    peak = max(terms)
    if peak == _NEG:
        return peak
    return peak + log(fsum(exp(v - peak) for v in terms))


def _logmass(p):
    return log(p) if p else _NEG


@dataclass(frozen=True, slots=True)
class State:
    logs: tuple = _START
    step: int = 0

    def __post_init__(self):
        require(type(self.logs) is tuple and len(self.logs) == 4
                and all(type(x) is float and isfinite(x) for x in self.logs)
                and max(self.logs) == 0. and type(self.step) is int
                and 0 <= self.step <= 256 and (self.step or self.logs == _START), "invalid posterior")

    def predict(self, base, atoms):
        """Prepare the entire distribution, without the accepted token or its mass."""
        require(self.step < 256 and type(base) is Distribution, "missing prior or end of suffix")
        require(type(atoms) is tuple and len(atoms) <= 512
                and all(type(p) is tuple and len(p) == 2 for p in atoms),
                "malformed passage distribution")
        last = -1
        for word, mass in atoms:
            require(type(word) is int and last < word < 248070
                    and type(mass) is float and 0. < mass <= 1., "invalid passage atom")
            last = word
        require(not atoms or abs(fsum(p for _, p in atoms) - 1.) < 1.e-13, "histogram mass")
        if atoms:
            norm = _logsum(self.logs)
            pair = tuple(_logsum(tuple(z + f(r) for z, r in zip(self.logs, RATES, strict=True))) - norm
                         for f in (lambda r: log1p(-r), _logmass))
            require(abs(_logsum(pair)) < 1.e-13, "mixture mass")
        else:
            pair = (0., _NEG)
        return Forecast(self, base, atoms, *pair)


@dataclass(frozen=True, slots=True)
class Forecast:
    state: State
    base: Distribution
    atoms: tuple
    log_base: float
    log_value: float

    def observe(self, word, native_nll):
        """Score the distribution first, then update one arm on this acceptance."""
        p = self.base.loss(word, native_nll)
        if not self.atoms:
            return p, None, State(self.state.logs, self.state.step + 1)
        value = dict(self.atoms).get(word, 0.)
        h = _logmass(value)
        result = -_logsum((self.log_base - p, self.log_value + h))
        require(isfinite(result) and result >= -1.e-12, "invalid loss")
        # An absent value makes the base probability a common factor.
        terms = tuple(z + (_logsum((log1p(-r) - p, _logmass(r) + h))
                           if value else log1p(-r))
                      for z, r in zip(self.state.logs, RATES, strict=True))
        peak = max(terms)
        nxt = State(tuple(v - peak for v in terms), self.state.step + 1)
        return max(0., result), value, nxt
