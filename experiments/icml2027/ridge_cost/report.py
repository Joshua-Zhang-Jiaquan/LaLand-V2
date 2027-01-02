"""Counterbalanced serial timing of C2, C4 and the exact ridge solve."""

from itertools import permutations
from math import isfinite

import numpy as np

from crossed_history.report import _table
from width_trial import _check, _keys

__all__ = ("order", "summarize", "validate", "render")
_PATHS = ("C2", "C4", "E")
_ORDERS = tuple(permutations(_PATHS))
_PAIRS = ("C4/E", "C2/E", "C4/C2")
_CLOCKS = ("cpu", "wall")
_CUTS = ("trace", "score")
_META = dict(documents=64, repetitions=6, draws=20000, seed=177313, primary="cpu/score/C4/E")


def order(index, repetition):
    """Return the registered path order for a zero-based history and repetition."""
    _check(type(index) is int and 0 <= index < 64 and type(repetition) is int and 0 <= repetition < 6,
           "invalid history or repetition")
    return _ORDERS[(index + repetition) % 6]


def _read(records):
    _check(type(records) in (list, tuple) and len(records) == 64, "expected 64 histories")
    histories = []
    for i, history in enumerate(records):
        _check(type(history) is dict, "expected a history dictionary")
        _keys(history, ("index", "trials"))
        _check(type(history["index"]) is int and history["index"] == i, "incorrect history order")
        trials = history["trials"]
        _check(type(trials) is list and len(trials) == 6, "expected six repetitions")
        paths = {p: [[], [], []] for p in _PATHS}
        for j, trial in enumerate(trials):
            _check(type(trial) is list and len(trial) == 3, "expected three timings")
            for pos, (p, r) in enumerate(zip(order(i, j), trial, strict=True)):
                _check(type(r) is dict, "expected a timing dictionary")
                _keys(r, ("path", *_CLOCKS))
                _check(type(r["path"]) is str and r["path"] == p, "incorrect path order")
                for c in _CLOCKS:
                    t = r[c]
                    _check(type(t) is list and len(t) == 2 and all(type(v) is int for v in t)
                           and 0 < t[0] < t[1], "expected increasing cumulative nanoseconds")
                paths[p][pos].append(r)
        histories.append(paths)
    return histories


def _draws():
    rng = np.random.Generator(np.random.PCG64(_META["seed"]))
    slots = rng.integers(16, size=(_META["draws"], 4, 16))
    slots *= 4
    slots += np.arange(4)[:, None]
    return slots.reshape(-1, 64)


def _cell(histories, clock, cut, ids):
    paths, ratios, doubled = {}, {}, {}
    for p in _PATHS:
        medians, positions = [], []
        for h in histories:
            pairs = [[r[clock][cut] for r in group] for group in h[p]]
            six = sorted(t for group in pairs for t in group)
            # Keep twice the median as an integer through comparison and division.
            medians.append(six[2] + six[3])
            positions.append([sum(group) / 2 for group in pairs])
        doubled[p] = medians
        median, p95 = np.quantile([v / 2 for v in medians], [.5, .95], method="linear")
        paths[p] = dict(median_ns=float(median), p95_ns=float(p95),
                        position_ns=np.median(positions, axis=0).tolist())
    for pair in _PAIRS:
        a, b = pair.split("/")
        values = list(zip(doubled[a], doubled[b], strict=True))
        ratios_by_history = np.array([x / y for x, y in values])
        sample = np.median(ratios_by_history[ids], axis=1, overwrite_input=True)
        ratios[pair] = dict(median=float(np.median(ratios_by_history)),
                            faster=sum(x < y for x, y in values),
                            ci95=np.quantile(sample, [.025, .975], method="linear").tolist())
    return dict(paths=paths, ratios=ratios)


def _checks(clocks):
    primary = clocks["cpu"]["score"]["ratios"]["C4/E"]
    criteria = dict(median=primary["median"] <= .90, upper=primary["ci95"][1] < 1.,
                    faster=primary["faster"] >= 48)
    return {**criteria, "pass": all(criteria.values())}


def summarize(records):
    """Return only pooled times and paired ratios from the 64 ordered histories."""
    histories = _read(records)
    ids = _draws()
    try:
        clocks = {c: {cut: _cell(histories, c, j, ids) for j, cut in enumerate(_CUTS)}
                  for c in _CLOCKS}
    except OverflowError as error:
        raise ValueError("unrepresentable timing") from error
    return validate(dict(**_META, clocks=clocks, checks=_checks(clocks)))


def _positive(x):
    return type(x) is float and isfinite(x) and x > 0.


def _times(path):
    _keys(path, ("median_ns", "p95_ns", "position_ns"))
    pos = path["position_ns"]
    _check(type(pos) is list and len(pos) == 3, "wrong position count")
    times = [path["median_ns"], path["p95_ns"], *pos]
    _check(all(_positive(t) and t >= 1. for t in times)
           and times[0] <= times[1], "invalid path times")
    return times


def validate(summary):
    """Verify the public schema, cumulative times and unrounded primary decision."""
    s = summary
    _keys(s, (*_META, "clocks", "checks"))
    _check(all(type(s[k]) is type(v) and s[k] == v for k, v in _META.items()), "wrong timing panel")
    _keys(s["clocks"], _CLOCKS)
    for cuts in s["clocks"].values():
        _keys(cuts, _CUTS)
        previous = {}
        for cut in _CUTS:
            cell = cuts[cut]
            _keys(cell, ("paths", "ratios"))
            _keys(cell["paths"], _PATHS)
            _keys(cell["ratios"], _PAIRS)
            for p, path in cell["paths"].items():
                times = _times(path)
                if cut == "score":
                    _check(all(b >= a + 1. for a, b in zip(previous[p], times, strict=True)),
                           "score must include trace")
                previous[p] = times
            for r in cell["ratios"].values():
                _keys(r, ("median", "ci95", "faster"))
                ci = r["ci95"]
                _check(_positive(r["median"]) and type(ci) is list and len(ci) == 2
                       and all(map(_positive, ci)) and ci[0] <= ci[1], "invalid timing ratio")
                _check(type(r["faster"]) is int and 0 <= r["faster"] <= 64, "invalid faster count")
                _check((r["faster"] >= 32 or r["median"] >= 1.)
                       and (r["faster"] <= 32 or r["median"] <= 1.), "inconsistent faster count")
    _check(s["checks"] == _checks(s["clocks"]) and all(type(x) is bool for x in s["checks"].values()),
           "inconsistent timing decision")
    return s


def render(summary):
    """Render deterministic aggregate Markdown with the registered CPU criterion."""
    s = validate(summary)
    primary = s["clocks"]["cpu"]["score"]["ratios"]["C4/E"]
    outcome = "Pass" if s["checks"]["pass"] else "Fail"
    out = [
        "# Cost of the ridge solve", "",
        f"**{outcome}** for the primary CPU comparison through scoring. The median C4/E "
        f"ratio was {primary['median']:.6f}, the upper 95% limit was {primary['ci95'][1]:.6f} "
        f"and C4 was faster on {primary['faster']} of 64 histories. Passing requires an "
        "unrounded median ≤ 0.90, upper limit < 1 and at least 48 strict wins. "
        "All other comparisons are descriptive.", "",
        "C2 and C4 use two and four conjugate gradient steps. E uses the exact solve. "
        "Each history includes all six path orders. Both timing cuts are cumulative. "
        "The score cut includes tracing. These measurements cover only the timed reader "
        "work and cannot establish end-to-end model latency.", "",
        "## Cumulative time in milliseconds", "",
        "Each path contributes its median over six repetitions per history. The table "
        "reports the median and 95th percentile across the 64 history medians. The last "
        "three columns show the median across histories of the mean of the two repetitions "
        "in each execution position.", "",
    ]
    cells = [(c, k, s["clocks"][c][k]) for c in _CLOCKS for k in _CUTS]
    _table(out, ("Clock", "Through", "Path", "Median", "P95", "First", "Second", "Third"),
           ((c, k, p, *(f"{t / 1e6:.6f}" for t in _times(cell["paths"][p])))
            for c, k, cell in cells for p in _PATHS))
    out.extend(["## Paired ratios", "",
                "Each ratio divides the two medians for the same history. Ratios below one "
                "favor the numerator. Ties do not count as faster. The 95% intervals use "
                "linear percentiles of bootstrap medians. All rows share 20,000 draws "
                "with PCG64 seed 177313, sampling 16 histories with replacement in each "
                "of English, Chinese, math and QA.", ""])
    _table(out, ("Clock", "Through", "Pair", "Median ratio", "95% interval", "Faster of 64"),
           ((c, k, p, f'{r["median"]:.6f}', f'[{r["ci95"][0]:.6f}, {r["ci95"][1]:.6f}]', r["faster"])
            for c, k, cell in cells for p in _PAIRS for r in (cell["ratios"][p],)))
    return "\n".join(out)
