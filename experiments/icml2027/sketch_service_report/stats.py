"""Four paired CPU paths. Only reduction of request records needs NumPy."""

from math import fsum, isfinite
from statistics import median

PATHS = ("N4", "C16", "GL", "GR")
INDEX = {"N4": 0, "C16": 262144, "GL": 6244416, "GR": 7333976}
CLOCKS = ("cpu", "wall")
PHASES = ("prefill", "first", "eight", "32", "33", "closed")
PAIRS = tuple(f"{a}/{b}" for i, a in enumerate(PATHS) for b in PATHS[:i])
FOCUS = ("GR/N4", "GR/C16")
PRIMARY = ("eight", "closed")
META = dict(unit="ns", documents=16, requests=64, targets_per_path=528, draws=10000, seed=42)


def _check(ok):
    if not ok:
        raise ValueError("inconsistent sketch service statistics")


def _fields(obj, names):
    _check(type(obj) is dict and set(obj) == set(names))


def _ordered(blocks):
    """Validate the calibrated_latency schedule and return domain-major rows.

    A block or run may also contain private receipts. Only the required fields
    contribute to the public statistics.
    """
    _check(type(blocks) is list and len(blocks) == 16)
    rows = [None] * 16
    for i, block in enumerate(blocks):
        slot, visit = divmod(i, 4)
        domain = (visit + 2 * slot) % 4
        _check(type(block) is dict and {"domain", "slot", "runs"} <= block.keys()
               and type(block["domain"]) is type(block["slot"]) is int
               and (block["domain"], block["slot"]) == (domain, slot)
               and type(block["runs"]) is list and len(block["runs"]) == 4)
        row = {}
        for offset, run in zip((0, 1, 3, 2), block["runs"], strict=True):
            path = PATHS[(offset + domain + slot) % 4]
            _check(type(run) is dict and {"path", "nll", "hits", "index_bytes", *CLOCKS} <= run.keys()
                   and run["path"] == path and type(run["index_bytes"]) is int
                   and run["index_bytes"] == INDEX[path] and type(run["hits"]) is int
                   and 0 <= run["hits"] <= 33 and type(run["nll"]) is float
                   and isfinite(run["nll"]) and run["nll"] >= 0)
            for clock in CLOCKS:
                times = run[clock]
                _check(type(times) is list and len(times) == 6
                       and all(type(v) is int and v > 0 for v in times)
                       and all(a < b for a, b in zip(times, times[1:])))
            row[path] = run
        rows[4 * domain + slot] = row
    return rows


def _primary(clock, pair, cut):
    return clock == "cpu" and pair in FOCUS and cut in PRIMARY


def _decide(ratios):
    flags = {}
    for pair in FOCUS:
        flags[pair] = {}
        for cut in PRIMARY:
            row = ratios["cpu"][pair][cut]
            flags[pair][cut] = row["ci9875"][1] <= 1.30 and row["within"] >= 12
    flags["all"] = all(flags[pair][cut] for pair in FOCUS for cut in PRIMARY)
    return flags


def _interval(draws, primary=False):
    import numpy as np
    tail = .00625 if primary else .025
    return np.quantile(draws, [tail, 1 - tail], method="linear").tolist()


def _times(values, ids):
    import numpy as np
    x = np.asarray(values, dtype=np.float64)
    boot = np.quantile(x[ids], [.5, .95], axis=1, method="linear")
    return dict(median=median(values), p95=float(np.quantile(x, .95, method="linear")),
                median_ci95=_interval(boot[0]), p95_ci95=_interval(boot[1]))


def _ratio(numerator, denominator, ids, primary):
    import numpy as np
    pairs = list(zip(numerator, denominator, strict=True))
    values = [a / b for a, b in pairs]
    boot = np.median(np.asarray(values)[ids], axis=1)
    # Count on the integer clocks before any rounding in the display.
    row = dict(median=median(values), faster=sum(a < b for a, b in pairs),
               within=sum(10 * a <= 13 * b for a, b in pairs))
    row["ci9875" if primary else "ci95"] = _interval(boot, primary)
    return row


def _quality(rows, control, ids):
    import numpy as np
    out = {}
    for metric, field in (("nll", "nll"), ("accuracy", "hits")):
        # Both use control minus GR. All sixteen denominators are 33.
        delta = [row[control][field] - row["GR"][field] for row in rows]
        draws = np.asarray(delta)[ids].sum(axis=1) / 528
        out[metric] = dict(mean=fsum(delta) / 528, ci95=_interval(draws))
    return out


def summarize(blocks):
    """Share the same 10,000 stratified document draws over clocks and quality."""
    import numpy as np
    rows = _ordered(blocks)
    slots = np.random.Generator(np.random.PCG64(42)).integers(4, size=(10000, 4, 4))
    ids = (slots + 4 * np.arange(4)[:, None]).reshape(10000, 16)
    paths = {}
    for p in PATHS:
        hits = sum(row[p]["hits"] for row in rows)
        paths[p] = dict(index_bytes=INDEX[p], hits=hits, accuracy=hits / 528,
                        mean_nll=fsum(row[p]["nll"] for row in rows) / 528,
                        cpu={}, wall={})
    ratios = {c: {pair: {} for pair in PAIRS} for c in CLOCKS}
    for c in CLOCKS:
        for j, cut in enumerate(PHASES):
            times = {p: [r[p][c][j] for r in rows] for p in PATHS}
            for p in PATHS:
                paths[p][c][cut] = _times(times[p], ids)
            for pair in PAIRS:
                a, b = pair.split("/")
                ratios[c][pair][cut] = _ratio(times[a], times[b], ids, _primary(c, pair, cut))
    quality = {p: _quality(rows, p, ids) for p in PATHS[:-1]}
    return validate(dict(META, paths=paths, ratios=ratios, quality=quality, decision=_decide(ratios)))


def _number(v):
    _check(type(v) is float and isfinite(v))
    return v


def _bounds(values, positive=True):
    _check(type(values) is list and len(values) == 2)
    lo, hi = map(_number, values)
    _check(lo <= hi and (not positive or lo > 0))
    return lo, hi


def _check_path(p, x):
    _fields(x, ("index_bytes", "mean_nll", "hits", "accuracy", *CLOCKS))
    _check(type(x["index_bytes"]) is int and x["index_bytes"] == INDEX[p]
           and type(x["hits"]) is int and 0 <= x["hits"] <= 528
           and _number(x["accuracy"]) == x["hits"] / 528 and _number(x["mean_nll"]) >= 0)
    for c in CLOCKS:
        _fields(x[c], PHASES)
        prev = (0.,) * 6
        for cut in PHASES:
            row = x[c][cut]
            _fields(row, ("median", "p95", "median_ci95", "p95_ci95"))
            m, high = _number(row["median"]), _number(row["p95"])
            a, b = _bounds(row["median_ci95"])
            u, v = _bounds(row["p95_ci95"])
            # Linear sample quantiles of sixteen integer timestamps.
            _check(m <= high and (2 * m).is_integer() and (4 * high).is_integer()
                   and a <= u and b <= v)
            now = (m, high, a, b, u, v)
            _check(all(x > y for x, y in zip(now, prev)))
            prev = now


def _check_ratio(cell, primary):
    key = "ci9875" if primary else "ci95"
    _fields(cell, ("median", "faster", "within", key))
    lo, hi = _bounds(cell[key])
    point = _number(cell["median"])
    fast, within = cell["faster"], cell["within"]
    _check(point > 0 and type(fast) is type(within) is int and 0 <= fast <= within <= 16)
    _check((fast <= 8 or point < 1.) and (fast >= 8 or point >= 1.)
           and (within <= 8 or point <= 1.30) and (within >= 8 or point > 1.30))
    _check((fast or lo >= 1.) and (fast < 16 or hi < 1.)
           and (within or lo > 1.30) and (within < 16 or hi <= 1.30))


def validate(summary):
    """Check public structure, units, directional counts and unrounded decisions."""
    _fields(summary, (*META, "paths", "ratios", "decision", "quality"))
    for name, expected in META.items():
        _check(type(summary[name]) is type(expected) and summary[name] == expected)
    paths, ratios = summary["paths"], summary["ratios"]
    _fields(paths, PATHS)
    for p in PATHS:
        _check_path(p, paths[p])
    _fields(ratios, CLOCKS)
    for clock, pairs in ratios.items():
        _fields(pairs, PAIRS)
        for pair, cuts in pairs.items():
            _fields(cuts, PHASES)
            for cut, cell in cuts.items():
                _check_ratio(cell, _primary(clock, pair, cut))
    _fields(summary["quality"], PATHS[:-1])
    for p, differences in summary["quality"].items():
        _fields(differences, ("nll", "accuracy"))
        for metric, cell in differences.items():
            _fields(cell, ("mean", "ci95"))
            lo, hi = _bounds(cell["ci95"], positive=False)
            if metric == "accuracy":
                _check(-1 <= lo <= hi <= 1
                       and _number(cell["mean"]) == (paths[p]["hits"] - paths["GR"]["hits"]) / 528)
            else:
                gap = paths[p]["mean_nll"] - paths["GR"]["mean_nll"]
                _check(abs(_number(cell["mean"]) - gap) <= 1e-12)
    actual, expected = summary["decision"], _decide(ratios)
    _fields(actual, (*FOCUS, "all"))
    _check(actual["all"] is expected["all"])
    for pair in FOCUS:
        _fields(actual[pair], PRIMARY)
        _check(all(actual[pair][k] is expected[pair][k] for k in PRIMARY))
    return summary
