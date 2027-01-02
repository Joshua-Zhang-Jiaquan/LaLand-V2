"""Explicit causal mixture with one immutable state per accepted prefix."""

from collections import Counter
from dataclasses import dataclass
from math import exp, fsum, isfinite, log

from copy_path import LIMIT, _winners, require

START, CUT, TARGETS = 524032, 258048, 256
PRIOR = (0., -log(3), -log(3), -log(3))
EMPTY = ((), (), ())
KEEP, SHARE = log(31/32), -log(32)


def _lse(values):
    m = max(values)
    return m + log(fsum(exp(v-m) for v in values))


def token(i):
    require(type(i) is int and 0 <= i < LIMIT, "invalid ID")
    return i


def empirical(rows, position):
    """Ties are counts by ID, independently for each key length."""
    require(type(rows) is tuple and len(rows) == 3, "three key lengths required")
    result = []
    for length, row in enumerate(rows, 1):
        require(type(row) is tuple and len(row) <= 4, "invalid candidate count")
        counts = Counter()
        upper = position
        for p, y in row:
            require(type(p) is int and length <= p < upper, "invalid posting order")
            upper = p
            counts[token(y)] += 1
        result.append(tuple(sorted((y, n/len(row)) for y, n in counts.items())))
    return tuple(result)


@dataclass(frozen=True)
class State:
    mode: str = "adaptive"
    step: int = 0
    logits: tuple = PRIOR

    def __post_init__(self):
        require(self.mode in ("adaptive", "fixed") and type(self.step) is int
                and 0 <= self.step <= TARGETS and type(self.logits) is tuple
                and len(self.logits) == 4 and max(self.logits) == 0.
                and all(type(x) is float and isfinite(x) for x in self.logits)
                and (self.step and self.mode == "adaptive" or self.logits == PRIOR),
                "invalid state")

    def predict(self, exact, short=EMPTY):
        """Exact is the intact four-ID row. Short is empty on a closed gate."""
        require(self.step < TARGETS, "suffix exhausted")
        if _winners(exact, START+self.step):
            require(short == EMPTY, "short lookup on a closed gate")
        channels = empirical(short, START+self.step)
        norm = _lse(self.logits)
        terms = {}
        for w, row in zip(self.logits[1:], channels, strict=True):
            for y, mass in row:
                terms.setdefault(y, []).append(w - norm + SHARE + log(mass))
        atoms = tuple((y, _lse(v)) for y, v in sorted(terms.items()))
        base = 1. - fsum(exp(w) for _, w in atoms)
        require(31/32 - 1e-14 <= base <= 1., "invalid neural mass")
        return Forecast(self, channels, base, atoms)


@dataclass(frozen=True)
class Forecast:
    """Probability is base times B plus exp(log_atoms[y]) if y is present."""

    prior: State
    channels: tuple
    base: float
    log_atoms: tuple

    def observe(self, y, base_nll):
        token(y)
        require(type(base_nll) is float and isfinite(base_nll) and base_nll >= 0,
                "invalid keyed loss")
        state = self.prior
        if not self.log_atoms:
            return base_nll, State(state.mode, state.step+1, state.logits)
        shared = log(self.base) - base_nll
        mass = dict(self.log_atoms).get(y)
        loss = -shared if mass is None else -_lse((shared, mass))
        require(-1e-12 <= loss <= base_nll-KEEP+1e-12, "backoff loss bound")
        weights = state.logits
        if state.mode == "adaptive":
            # Subtract the common log likelihood of B before updating.
            new = [weights[0]]
            for w, row in zip(weights[1:], self.channels, strict=True):
                p = dict(row).get(y)
                delta = _lse((KEEP, base_nll+SHARE+log(p))) if p else KEEP if row else 0.
                new.append(w + delta)
            peak = max(new)
            weights = tuple(w-peak for w in new)
        return max(0., loss), State(state.mode, state.step+1, weights)
