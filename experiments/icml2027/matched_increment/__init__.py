"""Aggregate paired, incremental CPU clocks on the registered 64 histories."""

from math import fsum, isclose, isfinite
from statistics import median

__all__ = ("summarize", "render")

_DOMAINS = ("English", "Chinese", "math", "QA")
_CLOCKS = {"wall": "Wall time", "process": "Process CPU time", "thread": "Thread CPU time"}
_ORDERS = ("C_first", "X_first")
_READERS = ("C", "X")
_WINS = ("C", "tie", "X")
_N, _T = 64, 256


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _keys(obj, expected):
    _check(type(obj) is dict and all(type(k) is str for k in obj) and obj.keys() == set(expected),
           "missing or unexpected fields")


def _number(x, *, signed=False):
    _check(type(x) is float and isfinite(x) and (signed or x > 0), "invalid clock or statistic")
    return x


def _count(x, expected):
    _check(type(x) is int and x == expected, "wrong observation count")


def _first(index):
    return (index // 4 + index % 4) % 2


def _check_rows(rows):
    _check(type(rows) is list and len(rows) == _N, "expected a list of 64 documents")
    for j, row in enumerate(rows):
        _keys(row, ("order", "C", "X"))
        order = row["order"]
        _check(type(order) is list and len(order) == 2 and all(type(k) is str for k in order)
               and order == (["C", "X"] if _first(j) == 0 else ["X", "C"]),
               "incorrect within-document order")
        for reader in _READERS:
            _keys(row[reader], _CLOCKS)
            for t in row[reader].values():
                _number(t)


def _units(total, n):
    mean = total / n
    return dict(mean_ms_per_document=mean * 1000, mean_us_per_token=mean * (1_000_000 / _T))


def _reader(times):
    total = fsum(times)
    return dict(total_seconds=total, median_seconds=median(times), **_units(total, len(times)))


def _group(rows, clock):
    pairs = [(r["C"][clock], r["X"][clock]) for r in rows]
    c, x = map(_reader, zip(*pairs))
    return dict(
        documents=len(rows), C=c, X=x,
        ratio_of_totals=x["total_seconds"] / c["total_seconds"],
        median_paired_difference_seconds=median(b - a for a, b in pairs),
        median_paired_ratio=median(_number(b / a) for a, b in pairs),
        faster=dict(C=sum(a < b for a, b in pairs), tie=sum(a == b for a, b in pairs),
                    X=sum(a > b for a, b in pairs)),
    )


def _clock(rows, name):
    by_order = {k: _group([r for j, r in enumerate(rows) if _first(j) == i], name)
                for i, k in enumerate(_ORDERS)}
    by_domain = {d: _group(rows[i::4], name) for i, d in enumerate(_DOMAINS)}
    return dict(all=_group(rows, name), order=by_order, domains=by_domain)


def summarize(rows):
    """Reduce 64 order-balanced pairs of positive, finite float seconds.

    Each row has exactly order (a two-item list), C and X. Both readers
    provide wall, process and thread seconds for all 256 accepted tokens.
    A positive X minus C time or X/C above one favors calibrated copy.
    The caller authenticates the document order. Multiple documents share
    the same within-pair order, so these clocks alone cannot identify them.
    """
    _check_rows(rows)
    try:
        result = dict(documents=_N, targets_per_document=_T, targets=_N * _T,
                      clocks={name: _clock(rows, name) for name in _CLOCKS})
        _validate(result)
        return result
    except OverflowError as exc:
        raise ValueError("unrepresentable timing aggregate") from exc


def _validate_group(g, n):
    _keys(g, ("documents", "C", "X", "ratio_of_totals", "median_paired_difference_seconds",
              "median_paired_ratio", "faster"))
    _count(g["documents"], n)
    _keys(g["faster"], _WINS)
    wins = g["faster"]
    _check(all(type(x) is int and x >= 0 for x in wins.values()) and sum(wins.values()) == n,
           "incorrect paired counts")
    for k in _READERS:
        row = g[k]
        _keys(row, ("total_seconds", "median_seconds", "mean_ms_per_document", "mean_us_per_token"))
        total = _number(row["total_seconds"])
        _check(_number(row["median_seconds"]) <= total, "median exceeds total")
        for field, expected in _units(total, n).items():
            _check(_number(row[field]) == expected, "incorrect per-unit conversion")
    ratio = g["X"]["total_seconds"] / g["C"]["total_seconds"]
    _check(_number(g["ratio_of_totals"]) == ratio, "incorrect ratio of totals")
    paired = _number(g["median_paired_ratio"])
    difference = _number(g["median_paired_difference_seconds"], signed=True)
    if wins["tie"] == n:
        _check(ratio == paired == 1.0 and difference == 0.0 and g["C"] == g["X"],
               "inconsistent exact ties")
    if wins["C"] > n // 2 or wins["X"] > n // 2:
        sign = 1 if wins["C"] > n // 2 else -1
        _check(sign * difference > 0 and sign * (paired - 1) >= 0,
               "paired medians disagree with majority")


def _validate(s):
    _keys(s, ("documents", "targets_per_document", "targets", "clocks"))
    _count(s["documents"], _N)
    _count(s["targets_per_document"], _T)
    _count(s["targets"], _N * _T)
    _keys(s["clocks"], _CLOCKS)
    for clock in s["clocks"].values():
        _keys(clock, ("all", "order", "domains"))
        total = clock["all"]
        _validate_group(total, _N)
        for axis, labels in (("order", _ORDERS), ("domains", _DOMAINS)):
            groups = clock[axis]
            _keys(groups, labels)
            for group in groups.values():
                _validate_group(group, _N // len(labels))
            for k in _WINS:
                _count(total["faster"][k], sum(g["faster"][k] for g in groups.values()))
            for k in _READERS:
                subtotal = fsum(g[k]["total_seconds"] for g in groups.values())
                _check(isclose(subtotal, total[k]["total_seconds"], rel_tol=1e-14),
                       "group totals do not reconcile")


def _groups(clock):
    yield "All", clock["all"]
    yield "C first", clock["order"]["C_first"]
    yield "X first", clock["order"]["X_first"]
    for d in _DOMAINS:
        yield d, clock["domains"][d]


def render(summary):
    """Render only checked aggregate fields, in a fixed order, with a final newline."""
    _validate(summary)
    out = [
        "# Incremental CPU time for calibrated copy and contextual prediction", "",
        "This offline CPU comparison uses the final 256 teacher-forced targets of each of "
        "64 familiar 16K histories, for 16,384 targets per reader. C is calibrated copy. "
        "X is the isolated contextual reader. Precomputed native outputs and prefix data "
        "are in memory. These clocks cover incremental reader work only. They exclude "
        "the native pass and cannot establish deployment latency or generation speed.", "",
        "Each document contributes one pair. Each reader runs first on eight documents per "
        "domain. Order and domain rows separately partition the same 64 pairs. Wall time "
        "can include scheduling delays. Process and thread CPU times are separate clocks.", "",
        "Totals are seconds. Medians and means are milliseconds per 256-target document. "
        "Microseconds per token divide total time by the number of scored targets.", "",
        "Paired medians use each document’s X minus C time and X/C ratio. The ratio of totals "
        "divides summed X time by summed C time. Positive differences and ratios above one "
        "favor C. Faster counts use exact comparisons before rounding.", "",
    ]
    for key, title in _CLOCKS.items():
        out.extend([
            "## " + title, "",
            "| Group | Docs | Reader | Total s | Median ms/doc | Mean ms/doc | Mean µs/token |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ])
        for label, g in _groups(summary["clocks"][key]):
            for reader in _READERS:
                x = g[reader]
                out.append(
                    f"| {label} | {g['documents']} | {reader} | {x['total_seconds']:.9f} | "
                    f"{x['median_seconds'] * 1000:.6f} | {x['mean_ms_per_document']:.6f} | "
                    f"{x['mean_us_per_token']:.6f} |"
                )
        out.extend([
            "", "| Group | Totals X/C | Median X − C (ms) | Median X/C | C faster | Ties | X faster |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for label, g in _groups(summary["clocks"][key]):
            wins = g["faster"]
            out.append(
                f"| {label} | {g['ratio_of_totals']:.6f} | "
                f"{g['median_paired_difference_seconds'] * 1000:.6f} | "
                f"{g['median_paired_ratio']:.6f} | {wins['C']} | {wins['tie']} | {wins['X']} |"
            )
        out.append("")
    return "\n".join(out)
