"""Aggregate 16 checked GR replay pairs without releasing request-level observations."""

from fractions import Fraction
from math import isfinite
from statistics import median

from sketch_stream_report import (_CLOCKS, _CLOSE, _EACH, _PREFILL, _SERIAL,
                                  _check, _ms, _nat)

__all__ = ("summarize", "render")
_ARMS = ("original", "optimized")
_OUTCOMES = ("original_faster", "ties", "optimized_faster")
_FIELDS = ("ns", "zero", "calls")
_N, _MARKS = 16, 3861


def _keys(obj, expected):
    _check(type(obj) is dict and all(type(k) is str for k in obj)
           and obj.keys() == set(expected), "missing or unexpected fields")


def _phases(phases, total, n):
    _keys(phases, _EACH)
    _check(_nat(total) and total > 0, "expected positive integer nanoseconds")
    for k, calls in _EACH.items():
        p = phases[k]
        _keys(p, _FIELDS)
        _check(all(_nat(v) for v in p.values()) and p["calls"] == n * calls,
               "invalid phase count")
        resolved = p["calls"] - p["zero"]
        _check(0 <= resolved <= p["ns"] and (resolved == 0) == (p["ns"] == 0),
               "impossible zero count or elapsed time")
    _check(sum(p["calls"] for p in phases.values()) == n * _MARKS
           and sum(p["ns"] for p in phases.values()) == total, "unreconciled clock")


def _rows(rows):
    _check(type(rows) is list and len(rows) == _N, "expected all 16 pairs")
    for i, row in enumerate(rows):
        _keys(row, ("index", "order", *_ARMS))
        _check(_nat(row["index"]) and row["index"] == i, "incorrect pair sequence")
        first = (i // 4 + i % 4) % 2
        order = row["order"]
        _check(type(order) is list and all(type(k) is str for k in order)
               and order == [_ARMS[first], _ARMS[1-first]], "incorrect execution order")
        for arm in _ARMS:
            _keys(row[arm], _CLOCKS)
            for clock in row[arm].values():
                _keys(clock, ("ns", "phases"))
                _phases(clock["phases"], clock["ns"], 1)


def _marginal(times):
    return dict(total_ns=sum(times), mean_ns=sum(times) / len(times), median_ns=median(times))


def _group(rows, clock):
    a, b = ([r[k][clock]["ns"] for r in rows] for k in _ARMS)
    ratios = [Fraction(x, y) for x, y in zip(a, b)]
    return dict(pairs=len(rows), original=_marginal(a), optimized=_marginal(b),
                ratio=sum(a) / sum(b), median_pair_ratio=float(median(ratios)),
                original_faster=sum(x < 1 for x in ratios), ties=ratios.count(1),
                optimized_faster=sum(x > 1 for x in ratios))


def _clock(rows, clock):
    groups = {a: _group([r for r in rows if r["order"][0] == a], clock) for a in _ARMS}
    phases = {}
    for a in _ARMS:
        seq = [r[a][clock]["phases"] for r in rows]
        phases[a] = {k: {f: sum(p[k][f] for p in seq) for f in _FIELDS} for k in _EACH}
    return dict(overall=_group(rows, clock), by_first=groups, phases=phases)


def _gate(g):
    # Keep the gate exact even when rounding the ratio would change the decision.
    return _meets_ratio(g) and g["optimized_faster"] >= 12


def _meets_ratio(g):
    return 2 * g["original"]["total_ns"] >= 3 * g["optimized"]["total_ns"]


def summarize(rows):
    """Reduce 16 in-order pairs to JSON-safe aggregate clock and phase counters.

    Each row supplies index, order and both original and optimized timings.
    For each of process, thread and wall supply ns and phases, including
    return. Each phase supplies ns, calls and zero. The caller authenticates
    histories, event order, equivalence, interruptions and checked outputs.
    """
    _rows(rows)
    try:
        clocks = {c: _clock(rows, c) for c in _CLOCKS}
        result = dict(pairs=_N, marks_per_request=_MARKS, clocks=clocks,
                      process_gate=_gate(clocks["process"]["overall"]))
        _validate(result)
        return result
    except OverflowError as exc:
        raise ValueError("unrepresentable aggregate time or ratio") from exc


def _number(x):
    _check(type(x) is float and isfinite(x) and x > 0, "invalid timing statistic")
    return x


def _check_group(g, n):
    _keys(g, ("pairs", *_ARMS, "ratio", "median_pair_ratio", *_OUTCOMES))
    _check(_nat(g["pairs"]) and g["pairs"] == n and all(_nat(g[k]) for k in _OUTCOMES)
           and sum(g[k] for k in _OUTCOMES) == n, "incorrect paired counts")
    for arm in _ARMS:
        m = g[arm]
        _keys(m, ("total_ns", "mean_ns", "median_ns"))
        total = m["total_ns"]
        _check(_nat(total) and total >= n and _number(m["mean_ns"]) == total / n,
               "incorrect request mean")
        mid = _number(m["median_ns"])
        _check(1 <= mid <= total / (n//2 + 1) and (2*mid).is_integer(),
               "impossible request median")
    a, b = (g[arm]["total_ns"] for arm in _ARMS)
    _check(_number(g["ratio"]) == a / b, "incorrect ratio of totals")
    middle = _number(g["median_pair_ratio"])
    if g["original_faster"] == 0:
        _check(a - b >= g["optimized_faster"], "inconsistent optimized direction")
    if g["optimized_faster"] == 0:
        _check(b - a >= g["original_faster"], "inconsistent original direction")
    if g["original_faster"] < n//2:
        _check(middle >= 1, "inconsistent paired median")
    if g["optimized_faster"] < n//2:
        _check(middle <= 1, "inconsistent paired median")


def _validate(s):
    _keys(s, ("pairs", "marks_per_request", "clocks", "process_gate"))
    _check(_nat(s["pairs"]) and s["pairs"] == _N and _nat(s["marks_per_request"])
           and s["marks_per_request"] == _MARKS, "unexpected panel or phase size")
    _keys(s["clocks"], _CLOCKS)
    for clock in s["clocks"].values():
        _keys(clock, ("overall", "by_first", "phases"))
        _keys(clock["by_first"], _ARMS)
        _keys(clock["phases"], _ARMS)
        both = clock["overall"]
        _check_group(both, _N)
        parts = clock["by_first"].values()
        for g in parts:
            _check_group(g, _N // 2)
        for k in _OUTCOMES:
            _check(sum(g[k] for g in parts) == both[k], "order counts do not reconcile")
        for arm in _ARMS:
            total = both[arm]["total_ns"]
            _check(sum(g[arm]["total_ns"] for g in parts) == total,
                   "order totals do not reconcile")
            _phases(clock["phases"][arm], total, _N)
    _check(s["process_gate"] is _gate(s["clocks"]["process"]["overall"]),
           "inconsistent process gate")


def _comparisons(out, clocks):
    out.extend([
        "## Paired request times", "",
        "Ratios divide original by optimized time. A ratio above one favors the optimized "
        "reader. Wins use strict comparisons of integer nanoseconds. The median paired "
        "ratio averages the two middle sorted ratios. Each order places its named reader first.",
        "",
        "| Clock | First | Pairs | Original total ms | Optimized total ms | Total ratio "
        "| Median paired ratio | Original wins | Ties | Optimized wins |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    medians = ["", "| Clock | First | Original median ms | Optimized median ms |",
               "| --- | --- | ---: | ---: |"]
    for c, name in _CLOCKS.items():
        clock = clocks[c]
        for key in ("Both orders", *_ARMS):
            g = clock["by_first"][key] if key in _ARMS else clock["overall"]
            a, b = (g[k] for k in _ARMS)
            out.append(f"| {name} | {key} | {g['pairs']} | {_ms(a['total_ns'])} | "
                       f"{_ms(b['total_ns'])} | {g['ratio']:.9g} | {g['median_pair_ratio']:.9g} | "
                       f"{g['original_faster']} | {g['ties']} | {g['optimized_faster']} |")
            medians.append(f"| {name} | {key} | {a['median_ns']/1e6:.7f} | "
                           f"{b['median_ns']/1e6:.7f} |")
    out.extend(medians)


def _breakdown(out, clocks):
    out.extend([
        "", "## Cost by stage", "",
        "Mean time includes a fresh index for each request. The stage columns sum 16 "
        "requests. Prefill covers initialization through local ingestion. Serial work "
        "runs from the native row to acceptance and recording. Closing includes release "
        "and return.", "",
        "| Clock | Reader | Mean ms/request | Prefill ms | Serial ms | Closing ms | Zero marks |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for c, name in _CLOCKS.items():
        for arm in _ARMS:
            total = clocks[c]["overall"][arm]["total_ns"]
            p = clocks[c]["phases"][arm]
            stages = [_ms(sum(p[k]["ns"] for k in group)) for group in (_PREFILL, _SERIAL, _CLOSE)]
            out.append(f"| {name} | {arm} | {_ms(total, _N)} | " + " | ".join(stages)
                       + f" | {sum(part['zero'] for part in p.values()):,} |")
    out.extend(["", "## Phase totals", "",
                "Calls, elapsed times and zero marks sum over all 16 requests per reader. "
                "A zero mark means the clock did not advance. Callback overhead is included.", ""])
    for arm in _ARMS:
        out.extend([f"### {arm.capitalize()}", "",
                    "| Phase | Calls | Process CPU ms | Process zeros | Thread CPU ms "
                    "| Thread zeros | Wall ms | Wall zeros |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for k, count in _EACH.items():
            parts = [f"`{k}`", f"{_N * count:,}"]
            for c in _CLOCKS:
                p = clocks[c]["phases"][arm][k]
                parts.extend((_ms(p["ns"]), f"{p['zero']:,}"))
            out.append("| " + " | ".join(parts) + " |")
        out.append("")


def render(summary):
    """Validate the aggregate shape, counts, arithmetic and gate. Return Markdown."""
    try:
        _validate(summary)
    except OverflowError as exc:
        raise ValueError("unrepresentable timing aggregate") from exc
    clocks = summary["clocks"]
    g = clocks["process"]["overall"]
    verdict = "met" if summary["process_gate"] else "missed"
    comparison = "reached" if _meets_ratio(g) else "fell below"
    out = [
        "# Paired serial GR reader cost", "",
        f"**Process CPU threshold {verdict}.** The optimized reader recorded "
        f"{g['optimized_faster']} strict wins in 16 pairs. The ratio of totals "
        f"({g['ratio']:.9g}× rounded) {comparison} the 1.5× cutoff before rounding. "
        "An integrated test requires both that ratio and at least 12 strict wins, "
        "plus separate equivalence checks on all 64 development histories.", "",
        "The timing panel uses the first 16 histories, four per domain, on one CPU thread. "
        "Each fresh replay consumes 12,288 lexical IDs and 3,840 local prompt states, then "
        "scores and accepts 256 tokens. All 4,096 neural states come from the short context. "
        "Each request includes 3,861 intervals per clock through return.", "",
    ]
    _comparisons(out, clocks)
    _breakdown(out, clocks)
    out.extend(["## Interpretation", "",
                "This comparison covers reader replay on precomputed inputs. Compilation, "
                "warm-up, data reads, training, neural computation, native scoring, GPU "
                "transfers and equivalence checks are outside the clocks. Shared CPU load "
                "can affect wall time. The threshold is descriptive and supports no claim "
                "about service latency or longer-context quality.", "",
                "The reducer checks execution order, phase multiplicities and elapsed sums "
                "for each request. The recorder must verify history identity, mark sequence, "
                "output bytes and work, and disclose any interrupted pairs.", ""])
    return "\n".join(out)
