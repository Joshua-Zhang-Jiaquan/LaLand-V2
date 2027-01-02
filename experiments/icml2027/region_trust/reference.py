"""Independent products for a single mean-field update on archived votes."""

from decimal import Decimal as D, localcontext
from math import exp, isfinite

from short_report_262 import require

from . import MODES, TOL

ZERO, ONE = D(0), D(1)


def useful(x):
    a = exp(-abs(x))
    return 1. / (1. + a) if x >= 0. else a / (1. + a)


class Products:
    """Retain positive likelihood factors for just the groups visited so far."""

    def __init__(self, opening, mode):
        require(opening in (12288, 258048) and mode in MODES, "unknown partition")
        self.n = opening // 4096
        self.mode = mode
        self.weights = {}
        self.error = dict(rate=0., native=0., sparse=0., loss=0., posterior=0.)

    def _index(self, position):
        if self.mode == "pool":
            return 0
        if self.mode == "stripe":
            return divmod(position, self.n)[1]
        return divmod(position, 4096)[0]

    def _match(self, name, expected, actual):
        delta = abs(float(expected) - float(actual))
        require(isfinite(delta) and delta <= TOL, "independent check failed for " + name)
        self.error[name] = max(self.error[name], delta)

    def forecast(self, bundle, forecast):
        """Compute the entire sparse law and freeze the current factors without labels."""
        with localcontext() as context:
            context.prec = 64
            local, remote = {}, {}
            for v in bundle.votes:
                masses = local
                if v.remote:
                    masses = remote.setdefault(self._index(v.position), {})
                masses[v.word] = masses.get(v.word, ZERO) + D(v.mass)
            require(tuple(sorted(remote)) == forecast.active, "wrong active set")
            atoms = local.copy()
            base = D(bundle.intact.base)
            factors = {}
            for g, actual in zip(forecast.active, forecast.rates, strict=True):
                yes, no = self.weights.get(g, (ONE, ONE))
                r = yes / (yes + no)
                self._match("rate", r, actual)
                mass = sum(remote[g].values(), ZERO)
                base += (ONE - r) * mass
                for w, m in remote[g].items():
                    atoms[w] = atoms.get(w, ZERO) + r * m
                factors[g] = (yes, no, r, mass, remote[g])
            self._match("native", base, forecast.law.base)
            actual = dict(forecast.law.atoms)
            for w in actual.keys() | atoms.keys():
                self._match("sparse", atoms.get(w, ZERO), actual.get(w, 0.))
            self._match("sparse", base + sum(atoms.values(), ZERO), 1.)
            return D(bundle.intact.base), local, factors

    def accept(self, evidence, y, nll, loss, before, after):
        """Products use shared pre-observation marginal probabilities for all groups."""
        with localcontext() as context:
            context.prec = 64
            base, local, factors = evidence
            p = (-D(nll)).exp()
            fixed = base * p + local.get(y, ZERO)
            share = {g: r * z.get(y, ZERO) + (ONE - r) * m * p
                     for g, (_, _, r, m, z) in factors.items()}
            total = fixed + sum(share.values(), ZERO)
            require(total > 0., "zero likelihood")
            self._match("loss", -total.ln(), loss)
            for g, (a, b, _, m, z) in factors.items():
                other = fixed + sum((v for j, v in share.items() if j != g), ZERO)
                yes, no = a * (other + z.get(y, ZERO)), b * (other + m * p)
                scale = max(yes, no)
                self.weights[g] = yes / scale, no / scale
            require(len(before.odds) == len(after.odds) == (1 if self.mode == "pool" else self.n)
                    and after.step == before.step + 1, "wrong memory size or time")
            for g, (old, new) in enumerate(zip(before.odds, after.odds, strict=True)):
                if g not in factors:
                    require(old == new, "changed unselected odds")
                else:
                    a, b = self.weights[g]
                    self._match("posterior", a / (a + b), useful(new))
