"""Reuse the frozen paired estimator with a query-count crossover and two opening cuts."""

from math import fsum, isclose, isfinite
from statistics import median

import numpy as np

from calibrated_latency import stats as prior
from confirmation_training.binding import bind

from . import PATHS, STEPS, TIMES, check

INDEX = {p: 262144 if p.startswith("C16") else 0 for p in PATHS}
FOCUS = "C16q2/C16q1"
CONTROL = "N4q2/N4q1"
PAIRS = (FOCUS, CONTROL)
FAMILIES = ("C16", "N4")
OPEN = {"open_1": (1, 0), "open_33": (4, 3)}
_ordered = bind(prior._ordered, PATHS=PATHS, INDEX=INDEX)
_validate = bind(prior.validate, PATHS=PATHS, INDEX=INDEX, FOCUS=FOCUS, PAIRS=PAIRS)
_timed = bind(prior.summarize, _ordered=_ordered, PATHS=PATHS, INDEX=INDEX, FOCUS=FOCUS,
              PAIRS=PAIRS, validate=_validate)


def _interval(values):
    return np.quantile(values, (.025, .975), method="linear").tolist()


def _paired(a, b, draws):
    ratios = [x/y for x, y in zip(a, b, strict=True)]
    return dict(median=median(ratios), faster=sum(r > 1 for r in ratios),
                ci95=_interval(np.median(np.asarray(ratios)[draws], axis=1)))


def summarize(blocks):
    result = _timed(blocks)
    rows = _ordered(blocks)
    # Reconstruct the exact same document draws used in the cumulative estimator.
    slots = np.random.Generator(np.random.PCG64(42)).integers(4, size=(10000, 4, 4))
    draws = (slots + 4*np.arange(4)[:, None]).reshape(10000, 16)
    extras = {}
    for family in FAMILIES:
        one, two = (family + s for s in ("q1", "q2"))
        delta = [(r[one]["nll"] - r[two]["nll"])/STEPS for r in rows]
        item = dict(delta_nll=dict(mean=fsum(delta)/len(rows),
                                   ci95=_interval(np.asarray(delta)[draws].mean(axis=1))))
        for clock in TIMES:
            cuts = dict(OPEN)
            if family == "N4":
                cuts.update({key: (i, None) for i, key in enumerate(prior.PHASES)})
            item[clock] = {}
            for label, (end, start) in cuts.items():
                def time(path):
                    return [d[end] - (d[start] if start is not None else 0)
                            for d in (row[path][clock] for row in rows)]
                item[clock][label] = _paired(time(two), time(one), draws)
        extras[family] = item
    return validate(dict(result, paired=extras))


def _limits(cell, *, ratio=False):
    limits = cell["ci95"]
    check(type(limits) is list and len(limits) == 2
          and all(type(x) is float and isfinite(x) for x in limits)
          and limits[0] <= limits[1] and (not ratio or limits[0] > 0), "invalid interval")


def validate(report):
    _validate({k: v for k, v in report.items() if k != "paired"})
    check(set(report["paired"]) == set(FAMILIES), "missing paired family")
    for family, item in report["paired"].items():
        check(set(item) == {"delta_nll", *TIMES}, "missing matched controls")
        d = item["delta_nll"]
        means = [report["paths"][family + s]["mean_nll"] for s in ("q1", "q2")]
        check(set(d) == {"mean", "ci95"} and type(d["mean"]) is float
              and isfinite(d["mean"]) and isclose(d["mean"], means[0]-means[1],
                                                  rel_tol=0, abs_tol=1e-12), "NLL delta")
        _limits(d)
        for clock in TIMES:
            cuts = item[clock]
            check(set(cuts) == set(OPEN) | (set(prior.PHASES) if family == "N4" else set()),
                  "missing timing cuts")
            for key, cell in cuts.items():
                _limits(cell, ratio=True)
                x, n = cell["median"], cell["faster"]
                check(set(cell) == {"median", "ci95", "faster"} and type(x) is float
                      and isfinite(x) and x > 0 and type(n) is int and 0 <= n <= 16
                      and (n <= 8 or x > 1) and (n >= 8 or x <= 1)
                      and (n or cell["ci95"][1] <= 1)
                      and (n < 16 or cell["ci95"][0] > 1), "invalid paired timing")
                if key not in OPEN:
                    check(x == report["ratios"][clock][CONTROL][key]["median"],
                          "native ratio mismatch")
    return report
