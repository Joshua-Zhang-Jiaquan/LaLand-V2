"""One-thread service statistics for N4, C16, GL and continuation-only R0.

Use the same cumulative nanoseconds, four-way schedule, 33 supplied tokens
and paired bootstrap as sketch_service_report. Records must carry the actual
path and allocation at every visit. No original GR observation is accepted.
"""

from math import fsum
from types import FunctionType, MappingProxyType

from sketch_service_report import report, stats
from sketch_service_report.stats import CLOCKS, PHASES, PRIMARY, _bounds, _check, _fields, _number

__all__ = ("summarize", "validate", "render", "PATHS", "INDEX", "CLOCKS", "PHASES", "PAIRS")

PATHS = ("N4", "C16", "GL", "R0")
INDEX = MappingProxyType(dict(N4=0, C16=262144, GL=6244416, R0=7295576))
PAIRS = tuple(f"{a}/{b}" for i, a in enumerate(PATHS) for b in PATHS[:i])
FOCUS = ("R0/N4", "R0/C16")


def _bind(fn, **deps):
    """Give an existing function a private, checked set of global dependencies."""
    _check(deps.keys() <= fn.__globals__.keys() and deps.keys() <= set(fn.__code__.co_names))
    return FunctionType(fn.__code__, {**fn.__globals__, **deps}, fn.__name__,
                        fn.__defaults__, fn.__closure__)


_ordered = _bind(stats._ordered, PATHS=PATHS, INDEX=INDEX)
_primary = _bind(stats._primary, FOCUS=FOCUS)
_decide = _bind(stats._decide, FOCUS=FOCUS)
_check_path = _bind(stats._check_path, INDEX=INDEX)


def _quality(rows, control, ids):
    # The original function uses a literal GR key. Compare directly with R0.
    import numpy as np

    differences = {}
    for metric, field in (("nll", "nll"), ("accuracy", "hits")):
        delta = [r[control][field] - r["R0"][field] for r in rows]
        boot = np.asarray(delta)[ids].sum(axis=1) / 528
        differences[metric] = dict(mean=fsum(delta) / 528, ci95=stats._interval(boot))
    return differences


def validate(summary):
    """Check the original public schema, signed R0 differences and four CPU gates."""
    _fields(summary, (*stats.META, "paths", "ratios", "quality", "decision"))
    for k, expected in stats.META.items():
        _check(type(summary[k]) is type(expected) and summary[k] == expected)
    paths = summary["paths"]
    _fields(paths, PATHS)
    for p in PATHS:
        _check_path(p, paths[p])
    ratios = summary["ratios"]
    _fields(ratios, CLOCKS)
    for clock, pairs in ratios.items():
        _fields(pairs, PAIRS)
        for pair, cuts in pairs.items():
            _fields(cuts, PHASES)
            for cut, cell in cuts.items():
                stats._check_ratio(cell, _primary(clock, pair, cut))

    _fields(summary["quality"], PATHS[:-1])
    for p, changes in summary["quality"].items():
        _fields(changes, ("nll", "accuracy"))
        for metric, cell in changes.items():
            _fields(cell, ("mean", "ci95"))
            lo, hi = _bounds(cell["ci95"], positive=False)
            mean = _number(cell["mean"])
            if metric == "accuracy":
                _check(-1 <= lo <= hi <= 1 and mean == (paths[p]["hits"] - paths["R0"]["hits"]) / 528)
            else:
                _check(abs(mean - (paths[p]["mean_nll"] - paths["R0"]["mean_nll"])) <= 1.e-12)
    flags, expected = summary["decision"], _decide(ratios)
    _fields(flags, (*FOCUS, "all"))
    _check(flags["all"] is expected["all"])
    for pair in FOCUS:
        _fields(flags[pair], PRIMARY)
        _check(all(flags[pair][cut] is expected[pair][cut] for cut in PRIMARY))
    return summary


# All 64 recorded byte counts are checked against INDEX in _ordered before
# the original reducer emits that verified common capacity for each path.
summarize = _bind(stats.summarize, PATHS=PATHS, PAIRS=PAIRS, INDEX=INDEX, _ordered=_ordered,
                  _primary=_primary, _quality=_quality, _decide=_decide, validate=validate)
_render = _bind(report.render, PATHS=PATHS, PAIRS=PAIRS, FOCUS=FOCUS, validate=validate)


def render(summary):
    """Keep every original table. Adapt only literal prose after validating R0 fields."""
    text = _render(summary)
    old = "GR adds local semantic feedback."
    _check(text.count(old) == 1)
    new = ("R0 starts with an empty local index. Its first prediction uses GL. "
           "R0 stores each continuation token with its pre-emission code only after acceptance.")
    return text.replace(old, new).replace("GR", "R0")
