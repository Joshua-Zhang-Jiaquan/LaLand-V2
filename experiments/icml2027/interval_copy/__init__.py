"""One neural distribution, one continuation index and one extra log-odds scalar."""

from dataclasses import dataclass
from math import exp, expm1, isfinite, log, log1p

from dual_history import crop
from history_guard import BIT, CAP, _lse
from suffix_cache.engine import check, distribution, winners
from suffix_cache.index import Index

UPPER = log(expm1(CAP))
RULES = ("capped", "uncapped", "fixed")


def proposals(row, cut):
    """Form two sparse distributions with support inside one observed four-posting lookup."""
    local = winners(crop(row, cut))
    full = winners(row)
    longest = local[0][2] if local else 0
    remote = (
        full
        if (full and full[0][2] >= 8 and full[0][2] > longest and all(p < cut for p, _, _ in full))
        else ()
    )
    return distribution(local), distribution(remote)


def _evidence(votes, token, loss):
    """Log of ((baseline + votes)/2) divided by baseline at the observed token."""
    if not votes:
        return 0.0
    vote = dict(votes).get(token)
    if not vote:
        return -BIT
    x = loss + log(vote)
    if abs(x) < 0.5:
        return log1p(expm1(x) / 2)
    return max(0, x) + log1p(exp(-abs(x))) - BIT


@dataclass(frozen=True)
class Probability:
    """Log neural coefficient and additive log masses. A token can receive both kinds of vote."""

    neural: float = 0.0
    extra: tuple = ()

    def loss(self, token, base):
        check(
            type(token) is int and token >= 0 and type(base) in (float, int) and 0 <= base < 1e200,
            "invalid observation",
        )
        terms = [self.neural - base]
        delta = dict(self.extra).get(token)
        if delta is not None:
            terms.append(delta)
        value = -_lse(terms)
        check(isfinite(value) and value >= -1e-12, "invalid conditional probability")
        return max(0.0, value)

    def mix(self, votes, z):
        if not votes:
            return self
        # Weight of the votes is half of the current alternative posterior.
        r = min(z, 0.0) - log1p(exp(-abs(z))) - BIT
        keep = log1p(-exp(r))
        out = {k: keep + v for k, v in self.extra}
        for token, mass in votes:
            value = r + log(mass)
            out[token] = _lse((out[token], value)) if token in out else value
        return Probability(self.neural + keep, tuple(sorted(out.items())))


@dataclass(frozen=True)
class State:
    buffered: float = 0.0
    odds: float = UPPER
    rule: str = "capped"

    def __post_init__(self):
        check(
            self.rule in RULES
            and isfinite(self.buffered)
            and isfinite(self.odds)
            and (self.rule != "capped" or self.odds <= UPPER)
            and (self.rule != "fixed" or self.odds == UPPER),
            "wrong history state",
        )

    def predict(self, row, cut):
        local, remote = proposals(row, cut)
        base = Probability().mix(local, self.buffered)
        candidate = base.mix(remote, self.odds)
        return Prediction(candidate.neural, candidate.extra, self, local, remote, base)


@dataclass(frozen=True)
class Prediction:
    neural: float
    extra: tuple
    prior: State
    local: tuple
    remote: tuple
    buffered: Probability

    @property
    def admitted(self):
        return bool(self.remote)

    def observe(self, token, base):
        loss = self.buffered.loss(token, base)
        value = Probability(self.neural, self.extra).loss(token, base)
        p = self.prior
        z = p.odds + _evidence(self.remote, token, loss)
        if p.rule == "capped":
            z = min(UPPER, z)
        elif p.rule == "fixed":
            z = UPPER
        return State(p.buffered + _evidence(self.local, token, base), z, p.rule), value, loss


class Reader:
    """Call predict before consuming the observed token and its neural loss."""

    def __init__(self, prefix, start, targets):
        check(
            type(targets) is int
            and targets >= 1
            and type(start) is int
            and 0 <= start <= len(prefix) - 4,
            "invalid horizon",
        )
        self.index = Index(max(16, len(prefix) + targets))
        for t in prefix:
            self.index.append(t)
        self.start, self.remaining = start, targets
        self.state = State()
        self.pending = None

    def predict(self):
        check(self.remaining > 0, "episode complete")
        if self.pending is None:
            self.pending = self.state.predict(self.index.lookup(), self.start)
        return self.pending

    def observe(self, token, base):
        check(self.pending is not None, "predict first")
        state, loss, _ = self.pending.observe(token, base)
        self.index.append(token)
        self.state, self.pending = state, None
        self.remaining -= 1
        return loss
