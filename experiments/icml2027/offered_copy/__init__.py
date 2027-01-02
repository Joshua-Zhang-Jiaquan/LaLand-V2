"""Causal corrections to the allocation of an existing calibrated copy vote."""

from dataclasses import dataclass
from math import exp, fsum, isfinite, sqrt
from numbers import Real
from typing import NamedTuple

import calibrated_cache as calibrated
from backoff_state import TARGETS, token
from copy_path import require

CAPACITY = 256
MAX_OFFERS = 12
DECAY = 2.0 ** (-1 / 32)
PSEUDOCOUNT = 0.5
_MASS_LIMIT = 1.0 + 2.0 ** -20
_FP32 = 2.0 ** -23


class Losses(NamedTuple):
    original: float
    counts: float
    expected: float


def _nll(value):
    require(isinstance(value, Real) and not isinstance(value, bool)
            and isfinite(value) and value >= 0, "invalid native NLL")
    return float(value)


@dataclass(frozen=True, slots=True)
class Entry:
    """Counts immediately after the last offer, with a one-based time stamp."""

    word: int
    stamp: int
    observed: float
    expected: float

    def __post_init__(self):
        token(self.word)
        require(type(self.stamp) is int and 1 <= self.stamp <= TARGETS,
                "invalid offer time")
        require(all(type(x) is float and 0 <= x <= self.stamp * _MASS_LIMIT
                    for x in (self.observed, self.expected)), "invalid counts")

    def at(self, step):
        """Counts after exactly step accepted IDs, before a possible new offer."""
        require(type(step) is int and self.stamp <= step <= TARGETS, "invalid clock")
        decay = DECAY ** (step - self.stamp)
        return self.observed * decay, self.expected * decay


class _Offer(NamedTuple):
    word: int
    nll: float
    probability: float
    observed: float
    expected: float


def _tilt(distribution, offers, account):
    if len(offers) < 2:
        return distribution
    factors = []
    for offer in offers:
        denominator = PSEUDOCOUNT + (offer.expected if account else 0.0)
        ratio = (offer.observed + PSEUDOCOUNT) / denominator
        factors.append(sqrt(min(4.0, max(0.25, ratio))))
    if min(factors) == max(factors):
        return distribution
    atoms = [(k, a) for k, a in distribution.atoms if a > 0]
    changed = [(k, a * f) for (k, a), f in zip(atoms, factors, strict=True)]
    scale = fsum(a for _, a in atoms) / fsum(a for _, a in changed)
    return calibrated.Distribution(distribution.base, tuple((k, a * scale) for k, a in changed))


@dataclass(frozen=True, slots=True)
class State:
    """One immutable suffix state. Entries are ordered oldest first, then by ID."""

    control: calibrated.State = calibrated.State()
    next_position: int | None = None
    entries: tuple[Entry, ...] = ()

    def __post_init__(self):
        require(type(self.control) is calibrated.State, "invalid parent")
        require((self.step == 0 and self.next_position is None)
                or (self.step > 0 and type(self.next_position) is int
                    and self.step <= self.next_position <= 524288), "invalid prefix")
        require(type(self.entries) is tuple
                and len(self.entries) <= min(CAPACITY, self.step * MAX_OFFERS), "invalid size")
        last = (0, -1)
        words = set()
        for item in self.entries:
            require(type(item) is Entry and item.stamp <= self.step
                    and last < (item.stamp, item.word) and item.word not in words,
                    "inconsistent offer history")
            words.add(item.word)
            last = (item.stamp, item.word)

    @property
    def step(self):
        return self.control.step

    def predict(self, exact, group, position, native_nll):
        """Query the frozen native distribution once per distinct positive offer."""
        require(callable(native_nll), "pass a native NLL function")
        require(self.next_position is None or position == self.next_position,
                "nonconsecutive prefix")
        parent = self.control.predict(exact, group, position)
        history = {entry.word: entry for entry in self.entries}
        pending = []
        for word, addition in parent.atoms:
            if not addition:
                continue
            nll = _nll(native_nll(word))
            probability = parent.base * exp(-nll) + addition
            observed, expected = history[word].at(self.step) if word in history else (0., 0.)
            pending.append(_Offer(word, nll, probability, observed, expected))
        offers = tuple(pending)
        require(len(offers) <= MAX_OFFERS and fsum(exp(-a.nll) for a in offers) <= _MASS_LIMIT,
                "invalid native offer probabilities")
        return Forecast(self, position, parent, offers,
                        _tilt(parent.predictive, offers, False),
                        _tilt(parent.predictive, offers, True))


@dataclass(frozen=True, slots=True)
class Forecast:
    """All three distributions exist before accepting a token. No network is retained."""

    prior: State
    position: int
    _parent: calibrated.Forecast
    _pending: tuple[_Offer, ...]
    counts: calibrated.Distribution
    expected: calibrated.Distribution

    @property
    def original(self):
        return self._parent.predictive

    @property
    def offers(self):
        return tuple(a.word for a in self._pending)

    def observe(self, y, native_nll):
        """Score y under the frozen forecasts, then return losses and a fresh state."""
        token(y)
        nll = _nll(native_nll)
        seen = {a.word: a for a in self._pending}
        if y in seen:
            earlier = seen[y].nll
            require(abs(nll - earlier) <= _FP32 * max(1., earlier), "changed native NLL")
        else:
            require(fsum(exp(-a.nll) for a in self._pending) + exp(-nll) <= _MASS_LIMIT,
                    "inconsistent native probabilities")

        losses = Losses(self.original.loss(y, nll), self.counts.loss(y, nll),
                        self.expected.loss(y, nll))
        # Both corrections stay on the unmodified calibrated reader's trajectory.
        _, control = self._parent.observe(y, nll)
        old = tuple(item for item in self.prior.entries if item.word not in seen)
        updated = tuple(Entry(a.word, control.step, DECAY * a.observed + (a.word == y),
                              DECAY * a.expected + a.probability) for a in self._pending)
        return losses, State(control, self.position + 1, (old + updated)[-CAPACITY:])
