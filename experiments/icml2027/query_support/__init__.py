"""Post-score support changes on identical accepted prefixes."""

from collections.abc import Mapping

import numpy as np

from .report import render

__all__ = ["document", "summarize", "render"]

_WIDTH, _N, _DOCS, _DISTANCE = 16384, 256, 64, 4096
_SETS = ("positions", "words", "far_positions", "far_words")
_SIZES = ("single", "intact", "intersection", "union")
_GOLD = ("single", "intact", "both", "neither", "gained", "lost",
         "single_far", "intact_far", "single_far_only", "intact_far_only",
         "gained_far_only", "lost_far_only")


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _empty(n):
    return dict(targets=n, gold=dict.fromkeys(_GOLD, 0),
                **{key: dict.fromkeys((*_SIZES, "changed"), 0) for key in _SETS})


def _array(x):
    return isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)


def _side(side):
    _need(isinstance(side, tuple) and len(side) == 3 and all(map(_array, side)),
          "expected a tuple of position, word and validity matrices")
    p, w, v = map(np.asarray, side)
    _need(p.ndim == 2 and p.shape[0] == _N and p.shape[1] > 0 and p.shape == w.shape == v.shape
          and p.dtype == w.dtype == np.int64 and v.dtype == np.bool_, "invalid retrieval arrays")
    return p, w, v


def _support(x, side, j, stop):
    p, w, valid = side
    keep = valid[j]
    # Padding may contain out-of-range indices. Filter it before any lookup.
    p, w = p[j, keep], w[j, keep]
    _need(p.size and p.min() >= 0 and p.max() < stop, "empty or noncausal retrieval")
    positions = set(p.tolist())
    _need(len(positions) == len(p) and np.array_equal(x[p], w), "duplicate or misaligned retrieval")
    far = stop - p > _DISTANCE
    return (positions, set(w.tolist()), set(p[far].tolist()), set(w[far].tolist())), set(w[~far].tolist())


def document(x, single, intact):
    """Count support for one history after both forecasts are fixed. Return no IDs."""
    _need(_array(x) and x.shape == (_WIDTH,) and x.dtype in (np.int32, np.int64)
          and x.min() >= 0, "expected 16K nonnegative token IDs")
    single, intact = _side(single), _side(intact)
    row = _empty(_N)
    g = row["gold"]
    for j, stop in enumerate(range(_WIDTH - _N, _WIDTH)):
        a, near_a = _support(x, single, j, stop)
        b, near_b = _support(x, intact, j, stop)
        for name, first, second in zip(_SETS, a, b, strict=True):
            c = row[name]
            common = len(first & second)
            c["single"] += len(first)
            c["intact"] += len(second)
            c["intersection"] += common
            c["union"] += len(first) + len(second) - common
            c["changed"] += first != second

        y = int(x[stop])
        for name, side, near in (("single", a, near_a), ("intact", b, near_b)):
            g[name] += y in side[1]
            g[name + "_far"] += y in side[3]
            g[name + "_far_only"] += y in side[3] and y not in near
        if y in a[1] and y in b[1]:
            g["both"] += 1
        elif y in a[1]:
            g["lost"] += 1
            g["lost_far_only"] += y not in near_a
        elif y in b[1]:
            g["gained"] += 1
            g["gained_far_only"] += y not in near_b
        else:
            g["neither"] += 1
    return row


def _add(total, row):
    _need(isinstance(row, Mapping) and set(row) == set(total)
          and type(row["targets"]) is int and row["targets"] == _N, "invalid document counts")
    for name in (*_SETS, "gold"):
        part = row[name]
        _need(isinstance(part, Mapping) and set(part) == set(total[name]), "invalid fields")
        for k, value in part.items():
            _need(type(value) is int and value >= 0, "invalid count")
            total[name][k] += value

    for name in _SETS:
        c = row[name]
        a, b, common, union = (c[k] for k in _SIZES)
        _need(common <= min(a, b) and union == a + b - common
              and c["changed"] <= min(_N, union - common)
              and (c["changed"] == 0) == (common == union), "inconsistent set counts")
        if not name.startswith("far_"):
            _need(min(a, b) >= _N and common >= _N - c["changed"], "empty retrieval rows")
    for prefix in ("", "far_"):
        pos, words = row[prefix + "positions"], row[prefix + "words"]
        _need(words["changed"] <= pos["changed"] and
              all(words[k] <= pos[k] for k in ("single", "intact", "union")), "invalid word sets")
    for k in ("positions", "words"):
        _need(all(row["far_" + k][f] <= row[k][f] for f in _SIZES), "invalid distant subset")

    g, w = row["gold"], row["words"]
    _need(g["single"] == g["both"] + g["lost"] and g["intact"] == g["both"] + g["gained"]
          and g["single"] + g["gained"] + g["neither"] == _N
          and g["gained"] + g["lost"] <= w["changed"]
          and g["both"] <= w["intersection"], "inconsistent target coverage")
    for side, switch in (("single", "lost"), ("intact", "gained")):
        far = g[side + "_far"]
        only = g[side + "_far_only"]
        switched = g[switch + "_far_only"]
        _need(only <= far <= min(g[side], row["far_words"][side])
              and g[switch] <= w[side] - w["intersection"] and switched <= min(only, g[switch])
              and only - switched <= g["both"], "inconsistent distant target coverage")


def summarize(rows):
    """Pool set sizes across predictions before division. Rows must cover 64 documents."""
    rows = tuple(rows)
    _need(len(rows) == _DOCS, "expected all 64 documents")
    n = _DOCS * _N
    out = _empty(n)
    for row in rows:
        _add(out, row)
    out["documents"] = _DOCS
    for key in _SETS:
        c = out[key]
        c["mean"] = {k: c[k] / n for k in _SIZES}
        c["changed_fraction"] = c["changed"] / n
        for label, denom in (("retained", "single"), ("of_intact", "intact"), ("iou", "union")):
            c[label] = c["intersection"] / c[denom] if c[denom] else None

    g = out["gold"]
    g["net"] = g["intact"] - g["single"]
    g["far_only_net"] = g["gained_far_only"] - g["lost_far_only"]
    g["near_net"] = (g["gained"] - g["gained_far_only"]) - (g["lost"] - g["lost_far_only"])
    _need(g["net"] == g["gained"] - g["lost"] == g["far_only_net"] + g["near_net"],
          "target coverage identity failed")
    g["rates"] = {k: g[k] / n for k in _GOLD}
    g["change_pp"] = {k: 100 * g[k] / n for k in ("net", "near_net", "far_only_net")}
    return out
