"""Decide whether to pay for a passage read from the previously accepted prefix."""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p

from calibrated_cache import Distribution
from passage_read.mix import RATES, _logmass, _logsum
from short_report_262 import require

__all__ = ("POLICIES", "RATES", "State", "Forecast")
POLICIES = ("guard", "all", "prefix", "prior", "plain")
_UNIFORM = (0.,) * 4
_HALF = (0.,) + (-log(3.),) * 3
_OFF = tuple(log1p(-r) for r in RATES)
_ON = tuple(_logmass(r) for r in RATES)
_NEG = float("-inf")


def _validate(base, atoms):
    require(type(base) is Distribution and type(base.atoms) is tuple
            and all(type(x) is tuple and len(x) == 2 and type(x[0]) is int
                    and 0 <= x[0] < 248070 for x in base.atoms),
            "expected immutable safe distribution")
    require(type(atoms) is tuple and len(atoms) <= 512, "invalid passage support")
    last = -1
    for x in atoms:
        require(type(x) is tuple and len(x) == 2 and type(x[0]) is int
                and last < x[0] < 248070 and type(x[1]) is float and 0. < x[1] <= 1.,
                "malformed passage atom")
        last = x[0]
    require(not atoms or abs(fsum(p for _, p in atoms) - 1.) < 1.e-13, "passage mass")


@dataclass(frozen=True, slots=True)
class State:
    """One suffix, with max-centered log weights in RATES order."""

    policy: str
    step: int = 0
    logs: tuple | None = None

    def __post_init__(self):
        require(type(self.policy) is str and self.policy in POLICIES, "unknown read policy")
        require(type(self.step) is int and 0 <= self.step <= 256, "invalid suffix position")
        initial = _HALF if self.policy == "prior" else _UNIFORM
        if self.logs is None and not self.step:
            object.__setattr__(self, "logs", initial)
        require(type(self.logs) is tuple and len(self.logs) == len(RATES)
                and all(type(z) is float and isfinite(z) for z in self.logs)
                and max(self.logs) == 0. and (self.step or self.logs == initial),
                "invalid posterior")

    @property
    def allow(self):
        """No lookup or current outcome is needed for this decision."""
        if self.step == 256:
            return False
        if self.policy == "prefix":
            return self.step < 41
        if self.policy in ("guard", "plain"):
            # Q_r >= (1-r)P. Even on a complete miss, posterior mass on
            # r=0 must stay <= 1/2. From a 1/4 prior this costs at most
            # log 2 versus P. Skipping freezes the same decision forever.
            worst = fsum(exp(z) * (1. - r) for z, r in zip(self.logs[1:], RATES[1:]))
            return exp(self.logs[0]) <= worst
        return True

    def predict(self, base, atoms):
        """Freeze the mixture before the next accepted ID and native score."""
        require(self.step < 256, "suffix exhausted")
        _validate(base, atoms)
        require(self.allow or not atoms, "lookup supplied after stop")
        if not atoms:
            return Forecast(self, base, (), 0., _NEG)
        norm = _logsum(self.logs)
        off, on = (_logsum(tuple(z + x for z, x in zip(self.logs, factors))) - norm
                   for factors in (_OFF, _ON))
        require(abs(_logsum((off, on))) < 1.e-13, "posterior normalization")
        return Forecast(self, base, atoms, off, on)


@dataclass(frozen=True, slots=True)
class Forecast:
    """Interpolate P=S+aN with S+aH, or with H alone for the plain control."""

    state: State
    base: Distribution
    atoms: tuple
    _off: float
    _on: float

    @property
    def rate(self):
        """Mean r. Protected policies allocate base.base times this amount to H."""
        if not self.atoms:
            return 0.
        weights = tuple(map(exp, self.state.logs))
        return fsum(w * r for w, r in zip(weights, RATES)) / fsum(weights)

    def observe(self, word, native_nll):
        """Score once and return a new state. A skipped or empty read freezes trust."""
        p = self.base.loss(word, native_nll)
        s = self.state
        if not self.atoms:
            return p, State(s.policy, s.step + 1, s.logs)

        endpoint = _logmass(dict(self.atoms).get(word, 0.))
        if s.policy != "plain":
            # No support filtering. A shared ID receives both increments.
            sparse = dict(self.base.atoms).get(word, 0.)
            endpoint = _logsum((_logmass(sparse), log(self.base.base) + endpoint))
        loss = -_logsum((self._off - p, self._on + endpoint))
        require(isfinite(loss) and loss >= -1.e-12, "invalid mixture loss")

        # Cancel the common base term on a miss of the entire endpoint.
        # A miss of H alone is insufficient if S assigns positive mass.
        terms = tuple(z + (off if endpoint == _NEG else _logsum((off - p, on + endpoint)))
                      for z, off, on in zip(s.logs, _OFF, _ON))
        peak = max(terms)
        return max(0., loss), State(s.policy, s.step + 1, tuple(z - peak for z in terms))
