"""Causal suffix pooling and a vocabulary update that blocks repeated bigrams."""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log

from calibrated_cache import FRACTIONS
from short_report_262 import require

from . import pooled, unique

LEVELS = (4, 8, 16)
RATE = 1/32


def _logsum(values):
    peak = max(values)
    return peak + log(fsum(exp(v-peak) for v in values))


def _plus(cost, mass):
    """NLL when adding a nonnegative atom to a positive base probability."""
    return -_logsum((-cost, log(mass))) if mass else cost


def _mix(prior, costs):
    """Evaluate the predictive mixture, then return the new log weights."""
    values = tuple(a-b for a, b in zip(prior, costs, strict=True))
    total = _logsum(values)
    loss = _logsum(prior) - total
    require(isfinite(loss) and loss >= -1.e-12, "invalid mixture")
    return max(loss, 0.), tuple(z-total for z in values)


def _prior(n):
    return (-log(2.),) + (-log(2*n),)*n


@dataclass(frozen=True, slots=True)
class Bank:
    copies: pooled.Index
    types: unique.Index
    pages: int

    @classmethod
    def build(cls, pages):
        return cls(pooled.Index(pages), unique.Index(pages), len(pages))

    def start(self, controls=True):
        p = _prior(self.pages)
        return State(self, ((0.,)*4,)*3, p, _prior(1) if controls else (),
                     p if controls else (), 0)


@dataclass(frozen=True, slots=True)
class State:
    bank: Bank
    gates: tuple
    weights: tuple
    pooled: tuple
    disabled: tuple
    step: int

    def read(self, context):
        """Receive the last sixteen visible IDs. No target or neural loss here."""
        require(self.step < 256, "suffix exhausted")
        length, counts, scanned = self.bank.copies.lookup(context)
        view = self.bank.types.lookup(int(context[-1]))
        terms = tuple((RATE/n if n else 0., -log(1.-RATE*(n-e)/n) if n else 0.)
                      for n, e in zip(view.sizes, view.excluded, strict=True))
        require(len(terms) == self.bank.pages and all(0 <= e <= n for n, e in
                zip(view.sizes, view.excluded, strict=True)), "invalid support")
        return Forecast(self, length, counts, scanned, view, terms)


@dataclass(frozen=True, slots=True)
class Observation:
    base: float
    state: float
    pooled: float | None
    disabled: float | None
    components: tuple
    gates: tuple
    owner: int | None


@dataclass(frozen=True, slots=True)
class Forecast:
    prior: State
    length: int
    counts: tuple
    scanned: int
    view: object
    terms: tuple

    def observe(self, token, recent):
        """Reveal one accepted ID and its already fixed recent-model NLL."""
        require(type(recent) is float and isfinite(recent) and recent >= 0., "invalid NLL")
        prior = self.prior
        owner = self.view.owner(token)
        base, gates, costs = recent, list(prior.gates), ()
        if self.length:
            j = LEVELS.index(self.length)
            frequency = dict(self.counts).get(token, 0) / sum(n for _, n in self.counts)
            costs = tuple(_plus(recent-log(1.-f), f*frequency) for f in FRACTIONS)
            base, gates[j] = _mix(gates[j], costs)
        # An observed token can receive an atom from at most one page.
        components = [base] + [base+penalty for _, penalty in self.terms]
        if owner is not None:
            components[1+owner] = _plus(components[1+owner], self.terms[owner][0])
        full, weights = _mix(prior.weights, components)
        require(owner is not None or full >= base-1.e-12, "credit without an eligible type")
        pooled_loss, disabled_loss = None, None
        uniform, off = (), ()
        if prior.pooled:
            average = log(len(self.terms)) - _logsum(tuple(-x for x in components[1:]))
            pooled_loss, uniform = _mix(prior.pooled, (base, average))
            # Only this diagnostic knows which is the aligned page. B stays fixed.
            disabled_loss, off = _mix(prior.disabled, (base, base, *components[2:]))
        result = Observation(base, full, pooled_loss, disabled_loss, tuple(components),
                             costs, owner)
        return result, State(prior.bank, tuple(gates), weights, uniform, off, prior.step+1)
