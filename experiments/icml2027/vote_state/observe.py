"""Hold calibrated evidence fixed and update trust only after scoring."""

from math import fsum

import numpy as np

from calibrated_cache import State as Reader
from remote_abstain.shares import predict as allocate
from short_report_262 import require

from . import ARMS, GATES, TOL
from .filter import PATHS, State
from .reference import verify


def audit_mix(keep, returned, forecast):
    """Check the coefficient of the native law and every sparse increment."""
    require(tuple(forecast.laws) == tuple(forecast.rates) == ARMS == PATHS,
            "wrong mixture paths")
    k, a = dict(keep.atoms), dict(returned.atoms)
    require(a.keys() <= k.keys(), "new candidates after abstention")
    err = 0.
    for path, law in forecast.laws.items():
        weight = forecast.rates[path]
        terms = dict(law.atoms)
        require(0. <= weight <= 1. and terms.keys() <= k.keys(), "unsupported mixture")
        d = abs(law.base - weight * keep.base - (1. - weight) * returned.base)
        err = max(err, d, abs(law.base + fsum(terms.values()) - 1.))
        for word, value in k.items():
            expected = weight * value + (1. - weight) * a.get(word, 0.)
            err = max(err, abs(terms.get(word, 0.) - expected))
    require(err <= TOL, "inconsistent sparse forecast")
    return err


def trajectory(opening, start, words, native, rows, groups, known):
    """Each opening is closed before the first target, in absolute coordinates."""
    require(len(opening) <= start and len(native) == len(known) == len(words)
            == len(rows) == len(groups) == 256, "wrong trace length")
    gates, flags = [], []
    losses = {k: [] for k in ARMS}
    rates = {k: [] for k in ARMS}
    seen = {name: dict(active=0, eligible=0, votes=0,
                       totals=dict.fromkeys(ARMS, 0.)) for name in GATES}
    state, reader = State(), Reader()
    width = 0
    error = 0.
    for i, (row, group) in enumerate(zip(rows, groups, strict=True)):
        require(state.step == reader.step == i, "step drift")
        f = reader.predict(row, group, start + i)
        pair = allocate(f, opening, row, group, start + i)
        count = sum(int(v.remote) for v in pair.votes)
        eligible = count > 0
        pred = state.predict(pair.intact, pair.abstain, f.gate, eligible)
        error = max(error, audit_mix(pair.intact, pair.abstain, pred))
        width = max(width, len(pair.intact.atoms))
        gates.append(f.gate)
        flags.append(eligible)
        for path in ARMS:
            rates[path].append(pred.rates[path])
        if f.gate is not None:
            active = seen[GATES[f.gate]]
            active["active"] += 1
            active["votes"] += count
            active["eligible"] += int(eligible)
            if eligible:
                for path in ARMS:
                    active["totals"][path] += pred.rates[path]
        # K and A, all rates and all seven distributions now exist.
        y, value = int(words[i]), float(native[i])
        scores, state = pred.observe(y, value)
        expected, reader = f.observe(y, value)
        require(float(known[i]) == expected == scores["keep"]
                and pair.abstain.loss(y, value) == scores["return"], "original law changed")
        for path in ARMS:
            loss = scores[path]
            require(np.isfinite(loss) and loss >= 0., "invalid loss")
            losses[path].append(loss)
    audit = verify(losses, rates, gates, flags)
    require(width <= 12 and state.step == reader.step == 256, "vocabulary or sequence drift")
    return dict(losses=losses, work=seen, checks=dict(audit, mass_error=error), width=width)


def summary(intact, exchanged, native, recent):
    """Reduce to one row for in-process resampling. Do not return target vectors."""
    def mean(x):
        require(len(x) == 256, "wrong episode")
        return fsum(map(float, x)) / 256

    scores = {k: mean(x) for k, x in intact["losses"].items()}
    scores.update(native=mean(native), recent=mean(recent))
    scores.update({"exchange_" + k: mean(x) for k, x in exchanged["losses"].items()})
    proof = [{k: r[k] for k in ("work", "checks", "width")} for r in (intact, exchanged)]
    return dict(scores=scores, proof=proof)
