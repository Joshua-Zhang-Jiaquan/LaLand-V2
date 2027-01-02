"""Second-stage trust in distant votes. Construct a fresh State for each suffix."""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log

from backoff_state import token
from calibrated_cache import Distribution
from copy_path import _sum, require

__all__ = ("PATHS", "State")
PATHS = ("keep", "return", "half", "pooled", "split", "switch", "safe")
_EXPERTS = ("split", "switch", "half")
_PAIR = (0.0, 0.0)
_GATES = (_PAIR, _PAIR)
_TRIPLE = (0.0, 0.0, 0.0)
_LOG_STAY, _LOG_FLIP = log(31 / 32), log(1 / 32)


def _center(scores):
    peak = max(scores)
    return tuple(x - peak for x in scores)


def _mean(logs, values):
    weights = tuple(map(exp, logs))  # Max-centered, so one weight is always 1.
    return fsum(w * v for w, v in zip(weights, values, strict=True)) / fsum(weights)


def _posterior(prior, names, scores):
    return _center(tuple(x + scores[k] for x, k in zip(prior, names, strict=True)))


def _transition(pair):
    # Multiply the unnormalized likelihoods by the symmetric two-state transition.
    k, a = pair
    return _center((_sum(k + _LOG_STAY, a + _LOG_FLIP), _sum(k + _LOG_FLIP, a + _LOG_STAY)))


def _atoms(law):
    require(
        type(law) is Distribution
        and type(law.atoms) is tuple
        and all(type(entry) is tuple for entry in law.atoms),
        "expected immutable distribution",
    )
    return {token(y): p for y, p in law.atoms}


def _blend(keep, abstain, local, rate):
    if rate == 1.0:
        return keep
    if rate == 0.0:
        return abstain
    # A word can occur both locally and remotely. Preserve its entire local share.
    atoms = tuple(
        (word, local.get(word, 0.0) + rate * (total - local.get(word, 0.0)))
        for word, total in keep.atoms
    )
    base = abstain.base + rate * (keep.base - abstain.base)
    return Distribution(base, atoms)


@dataclass(frozen=True, slots=True)
class State:
    """Log weights for K/A pairs and a single document-wide split/switch/half mixture."""

    pooled: tuple = _PAIR
    split: tuple = _GATES
    switch: tuple = _GATES
    safe: tuple = _TRIPLE
    step: int = 0

    def __post_init__(self):
        require(type(self.step) is int and 0 <= self.step <= 256, "invalid clock")
        require(
            all(type(v) is tuple and len(v) == 2 for v in (self.split, self.switch)),
            "two gate states required",
        )
        for v, initial in (
            (self.pooled, _PAIR),
            (self.safe, _TRIPLE),
            *((pair, _PAIR) for pair in (*self.split, *self.switch)),
        ):
            require(
                type(v) is tuple
                and len(v) == len(initial)
                and all(type(x) is float and isfinite(x) for x in v)
                and max(v) == 0.0
                and (self.step or v == initial),
                "invalid log weights",
            )

    def predict(self, keep, abstain, gate, eligible):
        """Freeze all predictions from the two existing endpoints before observing the ID."""
        require(self.step < 256, "suffix exhausted")
        require(gate is None or (type(gate) is int and gate in (0, 1)), "invalid gate")
        require(
            type(eligible) is bool and (not eligible or gate is not None), "invalid eligibility"
        )
        intact, local = _atoms(keep), _atoms(abstain)
        require(
            abstain.base >= keep.base
            and all(w in intact and p <= intact[w] for w, p in local.items()),
            "return must only remove sparse mass",
        )
        if not eligible:
            require(keep.base == abstain.base and intact == local, "ineligible endpoint change")
            return Forecast(
                self, gate, False, (keep,) * len(PATHS), (1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5)
            )

        pooled, split, switch = (
            _mean(logs, (1.0, 0.0)) for logs in (self.pooled, self.split[gate], self.switch[gate])
        )
        safe = _mean(self.safe, (split, switch, 0.5))
        rates = (1.0, 0.0, 0.5, pooled, split, switch, safe)
        laws = tuple(_blend(keep, abstain, local, r) for r in rates)
        return Forecast(self, gate, True, laws, rates)


@dataclass(frozen=True, slots=True)
class Forecast:
    """An immutable prediction. Expose fresh dictionaries to keep scoring independent of callers."""

    prior: State
    gate: int | None
    eligible: bool
    _laws: tuple
    _rates: tuple

    @property
    def laws(self):
        return dict(zip(PATHS, self._laws, strict=True))

    @property
    def rates(self):
        return dict(zip(PATHS, self._rates, strict=True))

    def observe(self, y, native_nll):
        """Score every law, then advance just the eligible experts and the suffix clock."""
        laws = self.laws
        losses = {k: law.loss(y, native_nll) for k, law in laws.items()}
        s, g = self.prior, self.gate
        if not self.eligible:
            return losses, State(s.pooled, s.split, s.switch, s.safe, s.step + 1)

        # On a common miss, cancel the native likelihood before rounding huge NLLs.
        if dict(laws["keep"].atoms).get(y, 0.0):
            scores = {k: -loss for k, loss in losses.items()}
        else:
            scores = {k: log(law.base) for k, law in laws.items()}
        pooled = _posterior(s.pooled, PATHS[:2], scores)
        split, switch = list(s.split), list(s.switch)
        split[g] = _posterior(split[g], PATHS[:2], scores)
        switch[g] = _transition(_posterior(switch[g], PATHS[:2], scores))
        safe = _posterior(s.safe, _EXPERTS, scores)
        return losses, State(pooled, tuple(split), tuple(switch), safe, s.step + 1)
