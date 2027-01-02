"""A causal mixture over normalized, calibrated sparse continuation distributions.

The bottom level updates within each opening. The top level carries evidence
for the recent-only expert and for each anonymous page across suffix tokens.
"""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log

from backoff_state import token
from calibrated_cache import Forecast
from short_report_262 import require


def _sum(xs):
    peak = max(xs)
    return peak + log(fsum(exp(v - peak) for v in xs))


def _normalize(xs):
    peak = max(xs)
    values = [x - peak for x in xs]
    z = _sum(values)
    return tuple(x - z for x in values)


@dataclass(frozen=True, slots=True)
class Prediction:
    """Log coefficients of a neural distribution plus sparse nonnegative increments."""

    base: float
    atoms: tuple

    def __post_init__(self):
        require(type(self.base) is float and isfinite(self.base)
                and -log(16.)-1e-12 <= self.base <= 1e-12
                and type(self.atoms) is tuple
                and all(token(k) == k and type(x) is float and isfinite(x)
                        for k, x in self.atoms)
                and tuple(sorted(dict(self.atoms).items())) == self.atoms
                and abs(_sum([self.base, *(x for _, x in self.atoms)])) < 1.e-12,
                "invalid sparse law")

    def loss(self, y, native):
        require(type(native) is float and 0. <= native < 1.e6, "invalid native likelihood")
        add = dict(self.atoms).get(token(y))
        a = self.base - native
        return max(0., -(a if add is None else _sum((a, add))))


def mixture(forecasts, logs):
    """Finish the full forecast before seeing the outcome, even for rare tokens."""
    base, atoms = [], {}
    for f, w in zip(forecasts, logs, strict=True):
        require(type(f) is Forecast and type(w) is float and isfinite(w),
                "expected one log weight per reader")
        base.append(log(f.base) + w)
        for k, a in f.atoms:
            if a:
                atoms.setdefault(k, []).append(log(a) + w)
    require(base and abs(_sum(logs)) < 1.e-12, "unnormalized weights")
    return Prediction(_sum(base), tuple((k, _sum(v)) for k, v in sorted(atoms.items())))


@dataclass(frozen=True, slots=True)
class Trust:
    """Recent first, then a symmetric block of m pages. No correct-address input."""

    mode: str
    step: int
    logs: tuple

    @classmethod
    def start(cls, m=23, mode="posterior"):
        require(type(m) is int and 1 <= m <= 23, "invalid page count")
        return cls(mode, 0, (-log(2.),) + (-log(2.*m),)*m)

    def __post_init__(self):
        require(self.mode in ("posterior", "fixed", "pooled")
                and type(self.step) is int and 0 <= self.step <= 256
                and type(self.logs) is tuple and 2 <= len(self.logs) <= 24
                and all(type(x) is float and isfinite(x) for x in self.logs)
                and abs(_sum(self.logs)) < 1.e-12, "invalid trust state")
        if self.step == 0 or self.mode == "fixed":
            require(self.logs == (-log(2.),) + (-log(2.*(len(self.logs)-1)),)*(len(self.logs)-1),
                    "changed prior")
        if self.mode == "pooled":
            require(len(set(self.logs[1:])) == 1, "page weights must be tied")

    def predict(self, forecasts):
        require(self.step < 256 and type(forecasts) is tuple and len(forecasts) == len(self.logs)
                and all(type(f) is Forecast and f.prior.step == self.step for f in forecasts),
                "misaligned forecast")
        return mixture(forecasts, self.logs)

    def observe(self, losses):
        """Consume one loss per specialist after scoring the actual token."""
        require(self.step < 256 and type(losses) is tuple and len(losses) == len(self.logs)
                and all(type(v) is float and isfinite(v) and v >= 0. for v in losses),
                "misaligned evidence")
        new = self.logs
        if self.mode != "fixed":
            if self.mode == "pooled":
                # Likelihood of the current *uniform mixture*, not average loss.
                pooled = log(len(losses)-1) - _sum([-x for x in losses[1:]])
                losses = (losses[0],) + (pooled,)*(len(losses)-1)
            min_loss = min(losses)
            centered = tuple(w - (x - min_loss)
                             for w, x in zip(self.logs, losses, strict=True))
            new = _normalize(centered)
        return Trust(self.mode, self.step+1, new)
