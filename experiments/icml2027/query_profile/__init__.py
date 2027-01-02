"""Equal-query checkpoint comparisons and decomposition of the fixed F2 change."""
from math import fsum, isclose, isfinite
from pathlib import Path
import hashlib
import json

import numpy as np

from history_profile import GROUPS
from history_profile.verify import bands, close
from refinement_trial import READERS, WIDTHS
from width_trial import _check, _keys, _matrix, _means, _reduce, _DOMAINS

ARMS = ("F1", "single", "intact")
VIEWS = tuple((a, w) for w in WIDTHS for a in ARMS)
N = 64 * 256
HERE = Path(__file__).resolve().parent
PROFILE = "a2aa668808954f494c0938ef07e54d978e70594a4ace838bfa06d8c882d3e95f"
LABELS = dict(native="Native", calibrated="Calibrated", contextual="Contextual",
              context_alternative="Separate confidence", lookup4="4K calibrated index")


def names(w):
    _check(w in WIDTHS, "unexpected width")
    return READERS if w == 4 else (*READERS, "lookup4")


def profile():
    buf = (HERE.parent / "history_profile" / "profile.json").read_bytes()
    _check(hashlib.sha256(buf).hexdigest() == PROFILE, "reference changed")
    return json.loads(buf)


def _turns(before, after, mask=None):
    ok = np.ones_like(before) if mask is None else mask
    return dict(fixed=int(np.sum(ok & after & ~before)), broken=int(np.sum(ok & before & ~after)))


def _summary(loss, before, after):
    _matrix(before, np.bool_)
    _matrix(after, np.bool_)
    docs = loss.mean(1)
    return dict(wins=int((docs > 0.).sum()), ties=int((docs == 0.).sum()),
                losses=int((docs < 0.).sum()), **_turns(before, after),
                **_means(docs))


def _profile(diff, before, after, membership):
    result = {}
    for j, k in enumerate(GROUPS):
        use = membership == j
        s = diff[use]
        result[k] = dict(targets=int(s.size), contribution=float(s.sum()) / N,
                         mean=float(s.mean()) if s.size else None,
                         **_turns(before, after, use))
    return result


def summarize(loss, hit, membership):
    """All forecasts use 64×256 ordered predictions from the same accepted prefixes."""
    _keys(loss, VIEWS)
    _keys(hit, VIEWS)
    _check(isinstance(membership, np.ndarray) and membership.shape == (64, 256)
           and membership.dtype == np.uint8 and membership.max() < 4, "invalid repeat groups")
    levels, diagnostics, effects = [], [], []
    gain = {}
    for a, w in VIEWS:
        view = a, w
        _keys(loss[view], names(w))
        _keys(hit[view], names(w))
        for k in names(w):
            x = _matrix(loss[view][k])
            h = _matrix(hit[view][k], np.bool_)
            levels.append(dict(arm=a, width=w, reader=k, correct=int(h.sum()), **_means(x.mean(1))))
    for w in WIDTHS:
        for k in names(w):
            first, short, full = (loss[a, w][k] for a in ARMS)
            fa, fb, fc = (hit[a, w][k] for a in ARMS)
            eq, extra = first - short, short - full
            direct = first - full
            _check(np.allclose(eq.mean(1) + extra.mean(1), direct.mean(1), atol=3.e-13, rtol=0.),
                   "mismatched loss path")
            item = dict(width=w, reader=k, equal=_summary(eq, fa, fb),
                        query=_summary(extra, fb, fc), total=_summary(direct, fa, fc),
                        groups=_profile(extra, fb, fc, membership))
            diagnostics.append(item)
            if k in READERS:
                gain[w, k] = extra.mean(1)
                effects.append((dict(kind="equal", reader=k, width=w), eq.mean(1)))
    for k in READERS:
        effects.append((dict(kind="additional", reader=k), gain[16, k]-gain[4, k]))
    result = _reduce(levels, effects)
    result["diagnostics"] = diagnostics
    verify(result)
    return result


def compare(left, right):
    close(left["mean"], right["mean"])
    for d in _DOMAINS:
        close(left["domains"][d], right["domains"][d])
    if "correct" in left:
        _check(left["correct"] == right["correct"], "incorrect top one")


def _valid(x, n):
    return type(x) is int and 0 <= x <= n


def _net(row, n):
    a, b = row["fixed"], row["broken"]
    _check(_valid(a, n) and _valid(b, n) and a+b <= n, "invalid hit counts")
    return a-b


def _aligned(record, a, b):
    _check(set(record["domains"]) == set(_DOMAINS), "wrong domains")
    close(record["mean"], a["mean"]-b["mean"])
    for d in _DOMAINS:
        close(record["domains"][d], a["domains"][d]-b["domains"][d])
    doc = [record[k] for k in ("wins", "ties", "losses")]
    _check(all(_valid(k, 64) for k in doc) and sum(doc) == 64, "invalid document counts")
    _check(_net(record, N) == b["correct"]-a["correct"], "incorrect accuracy gap")
    _check(record["fixed"] <= b["correct"] and record["broken"] <= N-b["correct"],
           "impossible contingency table")


def verify(result):
    bands(result, 12, 0)
    layout = [(a, w, k) for a, w in VIEWS for k in names(w)]
    rows = result["losses"]
    _check(layout == [(r["arm"], r["width"], r["reader"]) for r in rows], "wrong level order")
    levels = dict(zip(layout, rows, strict=True))
    for x in rows:
        _check(_valid(x["correct"], N) and set(x["domains"]) == set(_DOMAINS)
               and all(isfinite(v) and v >= 0. for v in x["domains"].values()), "invalid level")
        close(x["mean"], fsum(x["domains"].values())/4)
    counts = None
    detail = {}
    for item, (w, k) in zip(result["diagnostics"], [(w, k) for w in WIDTHS for k in names(w)],
                             strict=True):
        _check((item["width"], item["reader"]) == (w, k), "wrong diagnostic")
        a, b, c = [levels[m, w, k] for m in ARMS]
        _aligned(item["equal"], a, b)
        _aligned(item["query"], b, c)
        _aligned(item["total"], a, c)
        detail[w, k] = item
        g = item["groups"]
        _check(set(g) == set(GROUPS), "wrong groups")
        current = tuple(g[name]["targets"] for name in GROUPS)
        _check(all(_valid(v, N) for v in current) and sum(current) == N and
               (counts is None or counts == current), "unaligned target counts")
        counts = current
        for line in g.values():
            n = line["targets"]
            _check((line["mean"] is None) == (n == 0), "missing group")
            _net(line, n)
            close(line["contribution"], n*(line["mean"] or 0.)/N)
        close(fsum(line["contribution"] for line in g.values()), item["query"]["mean"])
        for name in ("fixed", "broken"):
            _check(sum(line[name] for line in g.values()) == item["query"][name], "incomplete groups")
    for i, r in enumerate(result["effects"]):
        k = READERS[i % 4]
        _check(k == r["reader"] and "simultaneous" in r, "incorrect paired result")
        if i < 8:
            w = WIDTHS[i//4]
            _check((r["kind"], r["width"]) == ("equal", w), "incorrect equal-budget row")
            compare(r, detail[w, k]["equal"])
        else:
            _check(r["kind"] == "additional" and "width" not in r, "wrong history difference")
            for d in _DOMAINS:
                close(r["domains"][d], detail[16, k]["query"]["domains"][d] -
                      detail[4, k]["query"]["domains"][d])
    return levels, detail
