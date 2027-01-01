"""Track up to four source positions while the recipient accepts new tokens."""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p

ENTRY, SURVIVAL = 1 / 32, 15 / 16
MODES = ("keyed", "scalar", "fixed")
LIMIT = 248070
LOG_TWO = log(2.0)
NEG = float("-inf")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _log(x):
    return log(x) if x else NEG


def _sum(x, y):
    big, small = max(x, y), min(x, y)
    return big if small == NEG else big + log1p(exp(small - big))


def _sigmoid(x):
    a = exp(-abs(x))
    return 1 / (1 + a) if x >= 0 else a / (1 + a)


def _id(token):
    require(type(token) is int and 0 <= token < LIMIT, "invalid token")


def _winners(row, position):
    require(
        type(position) is int
        and 0 <= position < 524288
        and type(row) is tuple
        and len(row) <= 4,
        "one bounded list of visible successors required",
    )
    upper = position
    best = 0
    for p, y, length in row:
        _id(y)
        require(
            type(p) is type(length) is int
            and 4 <= length <= 16
            and length <= p < upper,
            "invisible, unordered or invalid posting",
        )
        upper = p
        best = max(best, length)
    return tuple((p, y) for p, y, length in row if length == best)


def _mass(parts):
    buckets = {}
    for _, y, value in parts:
        buckets.setdefault(y, []).append(value)
    return tuple(sorted((y, fsum(x)) for y, x in buckets.items()))


@dataclass(frozen=True, slots=True)
class Distribution:
    """Probability = base times the reference distribution plus sparse token masses."""

    base: float
    atoms: tuple

    def __post_init__(self):
        require(
            0 < self.base <= 1
            and len(self.atoms) <= 4
            and all(0 <= p <= 1 for _, p in self.atoms)
            and len({k for k, _ in self.atoms}) == len(self.atoms)
            and abs(self.base + fsum(p for _, p in self.atoms) - 1) < 2e-13,
            "unnormalized sparse predictor",
        )

    def loss(self, token, base_loss):
        _id(token)
        require(isfinite(base_loss) and base_loss >= 0, "invalid base loss")
        extra = dict(self.atoms).get(token, 0.0)
        value = _sum(log(self.base) - base_loss, _log(extra))
        require(isfinite(value) and value <= 1e-12, "bad token probability")
        return max(0.0, -value)


@dataclass(frozen=True, slots=True)
class Forecast:
    prior: "State"
    parts: tuple
    inner: Distribution
    predictive: Distribution

    def observe(self, token, base_loss):
        """Observe the accepted token only after the forecast. Return NLL and next state."""
        loss = self.predictive.loss(token, base_loss)
        inner = self.inner.loss(token, base_loss)
        updated = tuple(
            (p, exp(log(v) + inner)) for p, y, v in self.parts if y == token
        )
        odds = self.prior.odds + float(base_loss - inner)
        return loss, State(self.prior.mode, odds, updated)


@dataclass(frozen=True, slots=True)
class State:
    mode: str = "keyed"
    odds: float = 0.0
    active: tuple = ()

    def __post_init__(self):
        require(
            self.mode in MODES
            and isfinite(self.odds)
            and type(self.active) is tuple
            and len(self.active) <= 4
            and all(
                type(p) is int and p >= 4 and 0 < z <= 1 + 1e-14 for p, z in self.active
            )
            and len({p for p, _ in self.active}) == len(self.active)
            and fsum(z for _, z in self.active) <= 1 + 1e-14,
            "invalid keyed evidence",
        )

    def predict(self, row, position):
        choices = _winners(row, position)
        require(all(p < position - 1 for p, _ in self.active), "invisible prior credit")
        history = dict(self.active)
        total = fsum(history.values())
        parts = []
        for p, token in choices:
            if self.mode == "keyed":
                prior = history.get(p - 1, 0.0)
            elif self.mode == "scalar":
                prior = total / len(choices)
            else:
                prior = 0.0
            parts.append((p, token, ENTRY / len(choices) + (SURVIVAL - ENTRY) * prior))
        mass = fsum(v for _, _, v in parts)
        require(0 <= mass <= SURVIVAL + 1e-14, "excess continuation weight")
        atoms = _mass(parts)
        inner = Distribution(1 - mass, atoms)
        w = _sigmoid(self.odds)
        final = Distribution(1 - w * mass, tuple((y, w * v) for y, v in atoms))
        return Forecast(self, tuple(parts), inner, final)


def restrict(row, start):
    """Keep absolute positions when a left crop shortens a surviving match."""
    require(type(start) is int and start >= 0, "invalid start")
    return tuple(
        (p, y, min(length, p - start)) for p, y, length in row if p >= start + 4
    )


class Reader:
    """Online full-index policy with a constant number of posterior weights."""

    def __init__(self, prefix, *, mode="keyed"):
        from suffix_cache.index import Index

        total = len(prefix) + 256
        require(4096 <= total <= 524288, "out of range prompt")
        self.index = Index(total)
        for token in prefix:
            _id(token)
            self.index.append(token)
        self.start = total - 4096
        self.state = State(mode)
        self.local = 0.0
        self.remaining = 256
        self.pending = None

    def predict(self):
        if self.pending is not None:
            return self.pending[-1]
        require(self.remaining > 0, "episode finished")
        row = self.index.lookup()
        t = self.index.position
        active = _winners(restrict(row, self.start), t)
        near = _mass((p, y, 1 / len(active)) for p, y in active)
        weight = 0.5 * _sigmoid(self.local) if near else 0.0
        base = Distribution(1 - weight, tuple((y, weight * v) for y, v in near))
        predicted = self.state.predict(row, t)
        b = predicted.predictive
        atoms = _mass(
            [(None, y, v * b.base) for y, v in base.atoms]
            + [(None, y, v) for y, v in b.atoms]
        )
        result = Distribution(base.base * b.base, atoms)
        self.pending = near, base, predicted, result
        return result

    def observe(self, token, neural_loss):
        """Update both states before appending the ID to the history."""
        require(self.pending is not None, "predict first")
        near, base, forecast, joined = self.pending
        expected = joined.loss(token, neural_loss)
        loss, state = forecast.observe(token, base.loss(token, neural_loss))
        require(abs(expected - loss) < 1e-10, "component arithmetic")
        if near:
            log_q = _sum(-neural_loss, _log(dict(near).get(token, 0.0))) - LOG_TWO
            self.local += float(log_q + neural_loss)
        self.state = state
        self.pending = None
        self.index.append(token)
        self.remaining -= 1
        return expected
