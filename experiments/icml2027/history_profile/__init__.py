"""Attribute a paired history effect by prior occurrence distance after scoring."""

import math
from statistics import median

import numpy as np

from width_trial import _check, _matrix, _keys, _means, _DOMAINS

N = 256
WIDTH = 16384
CROP = 4096
CUT = WIDTH - CROP
GROUPS = ("inside", "boundary", "far", "unseen")
MODELS = ("F1", "F2")
VIEWS = tuple((m, w) for m in MODELS for w in (4, 16))
METHODS = ("native", "edit", "complete", "shared", "cache",
           "context_alternative", "calibrated", "contextual")
PAIRS = (
    ("N4", "N16", "Native"),
    ("R4", "R16", "Contextual"),
    ("A4", "A16", "Separate confidence"),
    ("C4_4", "C4_16", "Index with 4K model"),
    ("C16_4", "C16_16", "Index with 16K model"),
    ("C4_16", "C16_16", "Model with 16K index"),
)


def bucket(ids):
    """Groups depend on observed IDs only. Supply to the reducer after all predictions."""
    _check(isinstance(ids, np.ndarray) and ids.dtype == np.uint32 and ids.shape == (WIDTH,)
           and ids.max() < 248070, "wrong aligned history")
    out = np.empty(N, np.uint8)
    last = {int(word): j for j, word in enumerate(ids[:-N])}
    for j in range(WIDTH-N, WIDTH):
        label = int(ids[j])
        pos = last.get(label, -1)
        out[j - WIDTH + N] = (3 if pos < 0 else 0 if pos >= CUT
                               else 2 if j - pos > CROP else 1)
        last[label] = j
    return out


def _delta(left, right, first, second, include):
    selected = int(include.sum())
    value = left[include] - right[include]
    part = dict(targets=selected, contribution=float(value.sum())/include.size,
                gain=float(value.mean()) if selected else None)
    if first is None or second is None:
        return {**part, "better": None, "worse": None}
    return {**part, "better": int(np.sum(second & ~first & include)),
            "worse": int(np.sum(first & ~second & include))}


def _effect(a, b, loss, hit, categories):
    left, right = loss[a], loss[b]
    first, second = hit.get(a), hit.get(b)
    def view(use):
        out = _delta(left, right, first, second, use)
        out["groups"] = {g: _delta(left, right, first, second, use & (categories == j))
                         for j, g in enumerate(GROUPS)}
        groups = list(out["groups"].values())
        _check(sum(r["targets"] for r in groups) == out["targets"], "incomplete categories")
        _check(abs(sum(r["contribution"] for r in groups)-out["contribution"]) <= 1.e-12,
               "gain components do not sum")
        if first is not None and second is not None:
            for k in ("better", "worse"):
                _check(sum(r[k] for r in groups) == out[k], "wrong hit change counts")
        return out
    # Domain-specific partial gains are normalized by their own domain size.
    all_positions = np.ones_like(categories, dtype=bool)
    out = view(all_positions)
    domains = {}
    for i, name in enumerate(_DOMAINS):
        mask = np.zeros_like(all_positions)
        mask[i::4] = True
        sub = view(mask)
        sub["contribution"] *= 4
        for row in sub["groups"].values():
            row["contribution"] *= 4
        domains[name] = sub
    _check(abs(sum(m["gain"] for m in domains.values())/4-out["gain"]) <= 1.e-12,
           "wrong domain pooling")
    return dict(left=a, right=b, **out, domains=domains)


def _aligned(model, loss, hit, cross):
    values, correct = {}, {}
    for w in (4, 16):
        for reader, code in (("native", "N"), ("contextual", "R"),
                             ("context_alternative", "A"), ("calibrated", "C")):
            key = code + (str(w) if code != "C" else f"{w}_{w}")
            values[key] = loss[model, w][reader]
            correct[key] = hit[model, w][reader]
    values["C16_4"] = loss[model, 16]["lookup4"]
    correct["C16_4"] = hit[model, 16]["lookup4"]
    values["C4_16"] = cross[model]
    return values, correct


def summarize(loss, hit, cross, categories):
    """Aggregate only. All-zero hit changes are distinct from unavailable greedy scores."""
    _keys(loss, VIEWS)
    _keys(hit, VIEWS)
    _keys(cross, MODELS)
    _check(isinstance(categories, np.ndarray) and categories.dtype == np.uint8
           and categories.shape == (64, N) and categories.max() < 4, "wrong categories")
    levels = []
    for m, w in VIEWS:
        key = m, w
        names = (*METHODS, "lookup4") if w == 16 else METHODS
        _keys(loss[key], names)
        _keys(hit[key], names)
        for name in names:
            v = _matrix(loss[key][name])
            good = _matrix(hit[key][name], np.bool_)
            levels.append(dict(model=m, width=w, reader=name, correct=int(good.sum()),
                               by_domain={d: int(good[i::4].sum()) for i, d in enumerate(_DOMAINS)},
                               **_means(v.mean(axis=1))))
    effects = []
    for model in MODELS:
        _matrix(cross[model])
        values, good = _aligned(model, loss, hit, cross)
        for a, b, k in PAIRS:
            effects.append(dict(model=model, name=k, **_effect(a, b, values, good, categories)))
    return dict(documents=64, targets=64*N, levels=levels, effects=effects)


def memory(width):
    """Exact array sizes for one capture and the full-prefix dot score matrix."""
    _check(width in (4, 16), "unsupported width")
    w = width * 1024
    return dict(bf16_bytes=w * 640 * 2, fp32_bytes=w * 640 * 4,
                prefix_positions=sum(range(w-N, w)), query_cells=N * w,
                address_matrix_bytes=(N+2) * w * 4, context_cells=N * w)


def clocks(values):
    """Offline summaries per 256-forecast history. Include all samples."""
    _check(len(values) == 64 and all(math.isfinite(x) and x > 0 for x in values),
           "missing measurements")
    return dict(median_seconds=median(values), total_seconds=math.fsum(values),
                minimum_seconds=min(values), maximum_seconds=max(values))


def costs(scores, native_wall, native_cpu):
    """Input order must already match the authenticated paired documents."""
    _keys(scores, VIEWS)
    _keys(native_wall, VIEWS)
    _keys(native_cpu, [v for v in VIEWS if v != ("F2", 16)])
    result = []
    for view in VIEWS:
        m, w = view
        group = scores[view]
        _check([r["index"] for r in group] == list(range(64)), "unaligned clocks")
        t = dict(native_with_features_wall=clocks(native_wall[view]),
                 external_all_25_wall=clocks([r["all25_wall"] for r in group]),
                 external_all_25_cpu=clocks([r["all25_cpu"] for r in group]))
        if view in native_cpu:
            t["native_with_features_cpu"] = clocks(native_cpu[view])
        for name in (("calibrated", "lookup4") if w == 16 else ("calibrated",)):
            for measure, field in (("cpu", "cpu"), ("wall", "seconds")):
                t[f"{name}_{measure}"] = clocks([r["reader"][name][field] for r in group])
        result.append(dict(model=m, width=w, clocks=t, arrays=memory(w)))
    return result
