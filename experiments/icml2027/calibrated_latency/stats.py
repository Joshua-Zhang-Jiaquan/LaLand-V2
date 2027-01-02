"""Four path timings on paired CPU requests. The public checks require only Python."""

from math import fsum, isfinite
from statistics import median

PATHS = ("N4", "N16", "C4", "C16")
INDEX = dict(zip(PATHS, (0, 0, 65536, 262144)))
CLOCKS = ("cpu", "wall")
PHASES = ("prefill", "first", "eight", "32", "33", "closed")
FOCUS = "N16/C16"
PAIRS = (FOCUS, "N4/C4", "C4/C16", "N4/C16")
PRIMARY = ("eight", "closed")
META = dict(unit="ns", documents=16, requests=64, targets_per_path=528, draws=10000, seed=42)


def _check(ok):
    if not ok:
        raise ValueError("inconsistent paired request statistics")


def _fields(d, names):
    _check(type(d) is dict and set(d) == set(names))


def _value(v):
    _check(type(v) is float and isfinite(v) and v > 0)
    return v


def _interval(clock, phase):
    return "ci975" if clock == "cpu" and phase in PRIMARY else "ci95"


def _passes(cell):
    return cell["ci975"][0] > 1 and cell["faster"] >= 12


def _ordered(blocks):
    """Check all 64 requests and return them in domain-major, then slot order."""
    _check(type(blocks) is list and len(blocks) == 16)
    rows = [None] * 16
    for i, b in enumerate(blocks):
        slot, t = divmod(i, 4)
        domain = (t + 2 * slot) % 4
        _check(type(b) is dict and {"domain", "slot", "runs"} <= b.keys()
               and type(b["domain"]) is type(b["slot"]) is int
               and (b["domain"], b["slot"]) == (domain, slot)
               and type(b["runs"]) is list and len(b["runs"]) == 4)
        row = {}
        for offset, run in zip((0, 1, 3, 2), b["runs"], strict=True):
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


def summarize(blocks):
    """Couple every timing cut and clock to the same within-domain bootstrap slots."""
    import numpy as np

    rows = _ordered(blocks)
    slots = np.random.Generator(np.random.PCG64(42)).integers(4, size=(10000, 4, 4))
    ids = (slots + 4 * np.arange(4)[:, None]).reshape(10000, 16)
    paths, ratios = {}, {}
    for p in PATHS:
        hits = sum(row[p]["hits"] for row in rows)
        paths[p] = dict(index_bytes=INDEX[p], hits=hits, accuracy=hits / 528,
                        mean_nll=fsum(row[p]["nll"] for row in rows)/528)
    for clock in CLOCKS:
        ratios[clock] = {}
        for i, phase in enumerate(PHASES):
            times = {p: [row[p][clock][i] for row in rows] for p in PATHS}
            for p in PATHS:
                paths[p].setdefault(clock, {})[phase] = median(times[p])
            for pair in PAIRS:
                a, b = pair.split("/")
                values = [x / y for x, y in zip(times[a], times[b])]
                cell = dict(median=median(values))
                if pair == FOCUS:
                    key = _interval(clock, phase)
                    q = (.0125, .9875) if key == "ci975" else (.025, .975)
                    boot = np.median(np.asarray(values)[ids], axis=1)
                    cell[key] = np.quantile(boot, q, method="linear").tolist()
                    cell["faster"] = sum(x > y for x, y in zip(times[a], times[b]))
                ratios[clock].setdefault(pair, {})[phase] = cell
    decision = {k: _passes(ratios["cpu"][FOCUS][k]) for k in PRIMARY}
    return validate(dict(META, paths=paths, ratios=ratios, decision=decision))


def validate(summary):
    """Reject incomplete projections, wrong units, impossible counts and changed decisions."""
    _fields(summary, (*META, "paths", "ratios", "decision"))
    for name, expected in META.items():
        _check(type(summary[name]) is type(expected) and summary[name] == expected)
    paths, ratios = summary["paths"], summary["ratios"]
    _fields(paths, PATHS)
    for p, x in paths.items():
        _fields(x, ("index_bytes", "mean_nll", "hits", "accuracy", *CLOCKS))
        _check(type(x["index_bytes"]) is int and x["index_bytes"] == INDEX[p]
               and type(x["hits"]) is int and 0 <= x["hits"] <= 528
               and type(x["accuracy"]) is float and x["accuracy"] == x["hits"] / 528
               and type(x["mean_nll"]) is float and isfinite(x["mean_nll"]) and x["mean_nll"] >= 0)
        for clock in CLOCKS:
            _fields(x[clock], PHASES)
            prev = 0
            for phase in PHASES:
                val = _value(x[clock][phase])
                _check(val >= prev + 1 and (2 * val).is_integer())
                prev = val
    _fields(ratios, CLOCKS)
    for clock, pairs in ratios.items():
        _fields(pairs, PAIRS)
        for pair, cuts in pairs.items():
            _fields(cuts, PHASES)
            for phase, cell in cuts.items():
                key = _interval(clock, phase)
                _fields(cell, ("median", "faster", key) if pair == FOCUS else ("median",))
                point = _value(cell["median"])
                if pair == FOCUS:
                    n, limits = cell["faster"], cell[key]
                    _check(type(n) is int and 0 <= n <= 16 and type(limits) is list
                           and len(limits) == 2 and _value(limits[0]) <= _value(limits[1]))
                    _check((n <= 8 or point > 1) and (n >= 8 or point <= 1)
                           and (n or limits[1] <= 1) and (n < 16 or limits[0] > 1))
    _fields(summary["decision"], PRIMARY)
    for phase, flag in summary["decision"].items():
        _check(flag is _passes(ratios["cpu"][FOCUS][phase]))
    return summary


def render(summary):
    d = validate(summary)
    lines = [
        "## Timed requests", "",
        "Sixteen familiar development texts, 33 supplied tokens each, one CPU thread. "
        "Times are median cumulative milliseconds. Closed includes release. "
        "The 33rd token follows the first block commit. Wall time includes contention.", "",
        "| Clock | Path | Prefill | First | Eight | 32 | 33 | Closed |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for clock in CLOCKS:
        for p in PATHS:
            cells = " | ".join(f"{d['paths'][p][clock][k]/1e6:.3f}" for k in PHASES)
            lines.append(f"| {clock.upper()} | {p} | {cells} |")
    lines += ["", "## Paired time ratios", "",
              "Each entry is the median of within-text ratios. Above one favors the denominator. "
              "Wins count strictly faster C16 requests against N16. Both CPU decisions require "
              "an unrounded lower limit above one and at least 12 wins. Each uses a two-sided 97.5% "
              "interval. Other intervals are descriptive pointwise 95% limits.", "",
              "| Clock | Cut | " + " | ".join(PAIRS) + " | N16/C16 interval | Wins | CPU criterion |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for clock in CLOCKS:
        pairs = d["ratios"][clock]
        for k in PHASES:
            cells = " | ".join(f"{pairs[p][k]['median']:.4f}" for p in PAIRS)
            x, key = pairs[FOCUS][k], _interval(clock, k)
            a, b = x[key]
            status = ("met" if d["decision"][k] else "unmet") if key == "ci975" else "—"
            lines.append(f"| {clock.upper()} | {k} | {cells} | [{a:.4f}, {b:.4f}] | "
                         f"{x['faster']}/16 | {status} |")
    lines += ["", "Ten thousand paired bootstrap draws resample four texts per domain. "
              "The intervals omit variation across machines and training seeds.", "",
              "## Serial checks", "",
              "Mean loss and greedy accuracy over 528 accepted tokens per path are descriptive. "
              "The index allocation is per request.", "",
              "| Path | Index bytes | Nats per token | Greedy hits | Accuracy |",
              "|---|---:|---:|---:|---:|"]
    for p in PATHS:
        x = d["paths"][p]
        lines.append(f"| {p} | {x['index_bytes']:,} | {x['mean_nll']:.6f} | "
                     f"{x['hits']}/528 | {x['accuracy']:.2%} |")
    return "\n".join(lines)+"\n"
