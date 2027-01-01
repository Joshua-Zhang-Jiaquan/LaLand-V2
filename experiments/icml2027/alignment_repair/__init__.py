"""A causal, bounded mixture over alternate alignments at exact-lookup misses.

The supplied row must come from a verified prefix lookup. The read-only
opening supplies only the first CUT IDs in the corresponding history.
All conditional probabilities refer to a single unchanged predictor B.
"""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log
from numbers import Integral, Real

from copy_path import ENTRY, LIMIT, _winners, require

CUT, START, TARGETS = 258048, 524032, 256
KEEP = 1.0 - ENTRY
LIMIT_NLL = -log(KEEP)


def _token(x):
    require(isinstance(x, Integral) and type(x) is not bool and 0 <= x < LIMIT, "bad token")
    return int(x)


def _logsum(values):
    top = max(values)
    return top + log(fsum(exp(v - top) for v in values))


@dataclass(frozen=True)
class State:
    mode: str = "adaptive"
    step: int = 0
    starts: tuple = ()
    logits: tuple = ()
    depth: int = 0

    def __post_init__(self):
        require(self.mode in ("adaptive", "uniform") and type(self.step) is int
                and 0 <= self.step <= TARGETS and type(self.depth) is int
                and 0 <= self.depth < 4, "bad repair mode or cursor")
        require(type(self.starts) is tuple and type(self.logits) is tuple
                and len(self.starts) == len(self.logits) <= 12
                and len(self.starts) % 3 == 0, "bad hypothesis inventory")
        if not self.starts:
            require(self.depth == 0, "depth without evidence")
            return
        anchors = self.starts[::3]
        require(self.step > self.depth and all(type(s) is int for s in self.starts)
                and all(4 <= p < CUT - 5 for p in anchors)
                and all(p > q for p, q in zip(anchors, anchors[1:]))
                and self.starts == tuple(p + d for p in anchors for d in range(3)),
                "invalid opening addresses")
        require(all(type(w) is float and isfinite(w) for w in self.logits)
                and max(self.logits) == 0.0
                and (self.mode == "adaptive" and self.depth > 0 or min(self.logits) == 0.0),
                "invalid relative evidence")

    def predict(self, row, opening):
        """Freeze positions, restart candidates and sparse mass before accepting the token."""
        require(self.step < TARGETS and len(opening) == CUT, "wrong suffix or opening")
        winners = _winners(row, START + self.step)
        require(all(_token(opening[p]) == y for p, y in winners if p < CUT),
                "winner does not match its opening")
        if winners or not self.starts:
            return Forecast(self, winners, (), ())
        votes = tuple(_token(opening[s + self.depth]) for s in self.starts)
        by_id = {}
        for y, w in zip(votes, self.logits, strict=True):
            by_id.setdefault(y, []).append(w)
        common = log(ENTRY) - _logsum(self.logits)
        atoms = tuple((y, common + _logsum(ws)) for y, ws in sorted(by_id.items()))
        require(abs(fsum(exp(w) for _, w in atoms) - ENTRY) < 1e-14, "unnormalized mass")
        return Forecast(self, (), votes, atoms)


@dataclass(frozen=True)
class Forecast:
    """Probability of y is base * B(y) plus exp(log_atoms[y]) if present."""

    prior: State
    winners: tuple
    votes: tuple
    log_atoms: tuple

    @property
    def base(self):
        return KEEP if self.votes else 1.0

    def observe(self, token, base_nll):
        """Return the accepted ID's NLL and next state. Keep the baseline independent."""
        y = _token(token)
        require(isinstance(base_nll, Real) and type(base_nll) is not bool
                and isfinite(base_nll) and base_nll >= 0, "invalid base NLL")
        b = float(base_nll)
        prior, step = self.prior, self.prior.step + 1
        reset = State(prior.mode, step)
        if not self.votes:
            if any(t == y for _, t in self.winners):
                return b, reset
            starts = tuple(p + d for p, _ in self.winners if p + 5 < CUT for d in range(3))
            return b, State(prior.mode, step, starts, (0.,) * len(starts))
        common = log(KEEP) - b
        mass = dict(self.log_atoms).get(y)
        nll = -common if mass is None else -_logsum((common, mass))
        require(-1e-13 <= nll <= b + LIMIT_NLL + 1e-12, "invalid predictive mass")
        if prior.depth == 3:
            return max(nll, 0.), reset
        weights = prior.logits
        if prior.mode == "adaptive" and mass is not None:
            hit = _logsum((common, log(ENTRY)))
            new = tuple(w + (hit if x == y else common)
                        for x, w in zip(self.votes, weights, strict=True))
            peak = max(new)
            weights = tuple(w - peak for w in new)
        return max(nll, 0.), State(prior.mode, step, prior.starts, weights, prior.depth + 1)
