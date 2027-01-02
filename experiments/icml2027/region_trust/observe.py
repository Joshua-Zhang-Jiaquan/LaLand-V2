"""Use the exact postings already supplied to the frozen comparator."""
from math import fsum

from calibrated_cache import State as Reader
from remote_abstain.shares import predict as allocate
from short_report_262 import require

from . import MODES, TOL
from .reference import Products
from .state import State


def replay(previous, opening, start, words, native, rows, groups, known):
    cut = len(opening)
    require((start, cut) in ((16128, 12288), (524032, 258048)), "wrong prefix or region width")
    require(len(words) == len(native) == len(rows) == len(groups) == len(known) == 256,
            "wrong target count")
    reader = Reader()
    trust = {m: State.create(cut, m) for m in MODES}
    check = {m: Products(cut, m) for m in MODES}
    work = {m: dict(positions=0, multiple=0, revisits=0, updates=0, votes=0) for m in MODES}
    seen = {m: set() for m in MODES}
    rates = {m: [] for m in MODES}
    scores = {m: [] for m in MODES}
    drift = 0.
    for i, (row, group) in enumerate(zip(rows, groups, strict=True)):
        f = reader.predict(row, group, start + i)
        bundle = allocate(f, opening, row, group, start + i)
        remote = sum(int(v.remote) for v in bundle.votes)
        forecasts = {m: trust[m].predict(bundle) for m in MODES}
        evidence = {m: check[m].forecast(bundle, p) for m, p in forecasts.items()}
        for mode, forecast in forecasts.items():
            ids = forecast.active
            counters = work[mode]
            counters["positions"] += int(bool(ids))
            counters["multiple"] += int(len(ids) >= 2)
            counters["revisits"] += int(bool(seen[mode].intersection(ids)))
            counters["updates"] += len(ids)
            counters["votes"] += remote
            seen[mode].update(ids)
            rates[mode].extend(forecast.rates)
        # Only now is the accepted word or its native score supplied to the readers.
        y, nll = int(words[i]), float(native[i])
        for m, p in forecasts.items():
            value, state = p.observe(y, nll)
            require(value == p.law.loss(y, nll), "scored a different prediction")
            check[m].accept(evidence[m], y, nll, value, trust[m], state)
            trust[m] = state
            scores[m].append(value)
        parent, reader = f.observe(y, nll)
        drift = max(drift, abs(scores["pool"][-1] - previous["losses"]["pooled"][i]))
        require(drift <= TOL and parent == float(known[i]) == previous["losses"]["keep"][i]
                and bundle.abstain.loss(y, nll) == previous["losses"]["return"][i],
                "different calibrated, returned or pooled score")
    for m in MODES:
        require(trust[m].step == 256 and work[m]["updates"] == len(rates[m]), "lost an update")
        work[m]["retained"] = fsum(rates[m])
    errors = {k: max(c.error[k] for c in check.values()) for k in check["region"].error}
    return dict(region=fsum(scores["region"]) / 256, stripe=fsum(scores["stripe"]) / 256,
                work=work, errors=dict(errors, pooled=drift))
