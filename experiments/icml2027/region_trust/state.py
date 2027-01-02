"""Causal useful-versus-return odds over the current calibrated vote ledger."""

from dataclasses import dataclass
from math import fsum, isfinite, log

from backoff_state import token
from calibrated_cache import Distribution
from copy_path import _log, _sigmoid, _sum, require
from remote_abstain.shares import Forecast as Bundle, Vote

__all__ = ("State", "Forecast")

_START = {12288: 16128, 258048: 524032}


def _width(opening, mode):
    require(type(opening) is int and opening in _START, "invalid opening")
    require(type(mode) is str and mode in ("region", "stripe", "pool"), "invalid grouping")
    return 1 if mode == "pool" else opening // 4096


def _atoms(law):
    require(type(law) is Distribution and type(law.atoms) is tuple
            and all(type(a) is tuple for a in law.atoms), "expected immutable distribution")
    return {token(w): p for w, p in law.atoms}


def _group(bundle, state):
    require(type(bundle) is Bundle and type(bundle.votes) is tuple and len(bundle.votes) <= 12,
            "expected the bounded calibrated votes")
    intact, local = _atoms(bundle.intact), _atoms(bundle.abstain)
    groups, parts, near = {}, {}, {}
    position = _START[state.opening] + state.step
    for v in bundle.votes:
        require(type(v) is Vote and type(v.position) is int and 0 <= v.position < position
                and type(v.remote) is bool and v.remote == (v.position < state.opening),
                "invalid or invisible vote position")
        require(type(v.channel) is int and 1 <= v.channel <= 4
                and type(v.mass) in (float, int) and 0. <= v.mass <= 1., "invalid vote")
        w = token(v.word)
        parts.setdefault(w, []).append(v.mass)
        if not v.remote:
            near.setdefault(w, []).append(v.mass)
            continue
        # A one-slot pool always has index zero.
        g = v.position // 4096 if state.mode == "region" else v.position % len(state.odds)
        groups.setdefault(g, []).append((w, v.mass))
    for expected, actual in ((parts, intact), (near, local)):
        require(all(abs(fsum(expected.get(w, ())) - actual.get(w, 0.)) <= 1.e-13
                    for w in expected.keys() | actual.keys()), "inconsistent occurrence masses")
    active = tuple(sorted(groups))
    votes = tuple(tuple(groups[g]) for g in active)
    totals = tuple(fsum(m for _, m in entries) for entries in votes)
    require(abs(bundle.intact.base + fsum(totals) - bundle.abstain.base) <= 1.e-13,
            "inconsistent returned mass")
    return active, votes, totals, local


def _mixture(bundle, votes, totals, local, rates):
    keep, returned = bundle.intact, bundle.abstain
    if not votes:
        return keep
    if len(votes) == 1:
        # Use the same interpolation order as the original pooled filter.
        r = rates[0]
        if r == 0. or r == 1.:
            return keep if r else returned
        base = returned.base + r * (keep.base - returned.base)
        atoms = tuple((w, local.get(w, 0.) + r * (p - local.get(w, 0.))) for w, p in keep.atoms)
        return Distribution(base, atoms)

    parts = {w: [mass] for w, mass in local.items()}
    for entries, r in zip(votes, rates, strict=True):
        for w, mass in entries:
            parts.setdefault(w, []).append(r * mass)
    atoms = tuple((w, fsum(parts[w])) for w in sorted(parts))
    base = returned.base - fsum(r * m for r, m in zip(rates, totals, strict=True))
    return Distribution(base, atoms)


@dataclass(frozen=True, slots=True)
class State:
    opening: int
    mode: str
    step: int
    odds: tuple

    @classmethod
    def create(cls, opening, mode):
        """Start a fresh suffix with independent uniform binary priors."""
        return cls(opening, mode, 0, (0.,) * _width(opening, mode))

    def __post_init__(self):
        width = _width(self.opening, self.mode)
        require(type(self.step) is int and 0 <= self.step <= 256, "invalid suffix position")
        require(type(self.odds) is tuple and len(self.odds) == width
                and all(type(x) is float and isfinite(x) and (self.step or x == 0.)
                        for x in self.odds), "invalid log odds")

    def predict(self, bundle):
        """Fix the entire distribution before seeing the accepted word."""
        require(self.step < 256, "suffix exhausted")
        active, votes, totals, local = _group(bundle, self)
        rates = tuple(_sigmoid(self.odds[g]) for g in active)
        law = _mixture(bundle, votes, totals, local, rates)
        return Forecast(self, law, active, rates, bundle.intact, bundle.abstain, votes, totals)


def _update(prior, on, off):
    # Centered binary logs preserve the pooled filter's arithmetic. Never
    # reconstruct the odds from rates, which can round to either endpoint.
    return (min(0., prior) + on) - (min(0., -prior) + off)


def _likelihood(base, hit, native_nll):
    return min(0., _sum(log(base) - native_nll, _log(hit)))


@dataclass(frozen=True, slots=True)
class Forecast:
    prior: State
    law: Distribution
    active: tuple
    rates: tuple
    _keep: Distribution
    _return: Distribution
    _votes: tuple
    _totals: tuple

    def observe(self, word, native_nll):
        """Score once and update every active marginal using the same frozen rates."""
        loss = self.law.loss(word, native_nll)
        native_nll = float(native_nll)
        prior = self.prior
        odds = list(prior.odds)
        if len(self.active) == 1 and self._totals[0]:
            g = self.active[0]
            if dict(self._keep.atoms).get(word, 0.):
                on = -self._keep.loss(word, native_nll)
                off = -self._return.loss(word, native_nll)
            else:
                # The common neural log probability cancels exactly on misses.
                on, off = log(self._keep.base), log(self._return.base)
            odds[g] = _update(odds[g], on, off)
        elif len(self.active) > 1:
            local = dict(self._return.atoms).get(word, 0.)
            hits = tuple(fsum(m for w, m in entries if w == word) for entries in self._votes)
            kept = tuple(fsum(r*m for w, m in entries if w == word)
                         for r, entries in zip(self.rates, self._votes, strict=True))
            back = tuple((1.-r)*m for r, m in zip(self.rates, self._totals, strict=True))
            for i, g in enumerate(self.active):
                if not self._totals[i]:
                    continue
                # Sum the other groups directly. Subtracting this group's
                # support from a combined atom can erase a much smaller vote.
                base = fsum((self._keep.base, *back[:i], *back[i+1:]))
                other = fsum((local, *kept[:i], *kept[i+1:]))
                returned = base + self._totals[i]
                if other or hits[i]:
                    on = _likelihood(base, other + hits[i], native_nll)
                    off = _likelihood(returned, other, native_nll)
                else:
                    on, off = log(base), log(returned)
                odds[g] = _update(odds[g], on, off)
        return loss, State(prior.opening, prior.mode, prior.step + 1, tuple(odds))
