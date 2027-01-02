"""Offline comparisons. No measured result or target enters an earlier score."""

from math import fsum, isfinite

import numpy as np

from rate_archive import Archive, codec
from short_report_262 import require

from . import Packed

ARMS = ("M", "R", "B", "S")
PAIRS = {"B_M": ("B", "M"), "S_R": ("S", "R"),
         "R_M": ("R", "M"), "S_B": ("S", "B")}


class Replay(Archive):
    """Supply an audited matrix only to the exact corresponding request."""

    def __init__(self, store, queries, scores):
        require(type(store) is Archive and store.name == "M", "expected M")
        super().__init__(store.name, store.book, store.values, store.confidence)
        for k, a, shape in (("_request", queries, (258, 640)),
                            ("_matrix", scores, (258, 12288))):
            require(type(a) is np.ndarray and a.shape == shape and a.dtype == np.float32
                    and np.isfinite(a).all(), "wrong replay shape or type")
            fixed = np.frombuffer(a.tobytes(), np.float32).reshape(shape)
            object.__setattr__(self, k, fixed)

    def dot(self, current):
        require(type(current) is np.ndarray and current.dtype == np.float32
                and current.shape == self._request.shape
                and current.tobytes() == self._request.tobytes(), "different requests")
        return self._matrix


def compute(engine, store, queries):
    require(type(store) is Archive and store.name == "M" and
            type(queries) is np.ndarray and queries.shape == (258, 640) and
            queries.dtype == np.float32 and np.isfinite(queries).all(), "wrong inputs")
    packed = Packed(store.values)
    original = packed._data.transpose(0, 2, 1).reshape(-1, 160)
    require(original.tobytes() == store.values.tobytes(), "packing changed keys")

    def one(fn):
        return np.concatenate([fn(queries[i:i+1]) for i in range(len(queries))])

    def exact(x):
        return codec.scores(store.book, store.values, x)

    def approx(x):
        return engine.scores(store.book, packed, x, tile=512)

    return dict(M=exact(queries), R=one(exact), B=approx(queries), S=one(approx))


def scores(a, ref):
    """Inspect ties and certify the maximum lost margin row by row."""
    require(all(type(v) is np.ndarray and v.dtype == np.float32 and v.ndim == 2
                and min(v.shape) > 0 and np.isfinite(v).all() for v in (a, ref))
            and a.shape == ref.shape, "bad scores")
    delta = np.abs(np.subtract(a, ref, dtype=np.float64))
    maximum = delta.max(axis=1)
    first, best = a.argmax(axis=1), ref.argmax(axis=1)
    rows = np.arange(len(a))
    loss = np.subtract(ref[rows, best], ref[rows, first], dtype=np.float64)
    require(((loss >= 0.) & (loss <= 2.*maximum)).all(), "lost margin bound")
    return dict(terms=a.size, queries=len(a), outside=int((delta > 2.e-6).sum()),
                changed=int((first != best).sum()), strict=int((loss > 0.).sum()),
                peak_margin=float(loss.max()), mean_error=float(delta.mean()),
                peak_error=float(maximum.max()))


def _law(z, native_tail):
    names = {"known", "known_mass", "tail", "winner", "choices", "novel_best",
             "novel_winner", "shifts", "normalization"}
    require(set(z) == names, "incomplete distribution")
    seen = z["known_mass"]
    require(seen.ndim == 2 and seen.shape[0] == 256, "wrong mass geometry")
    for k in names:
        v = z[k]
        shape = {"choices": (256, 62), "shifts": (256, 400),
                 "known_mass": seen.shape}.get(k, (256,))
        expected = np.int32 if k in ("known", "choices", "winner", "novel_winner") else np.float64
        require(type(v) is np.ndarray and v.shape == shape and v.dtype == expected
                and np.isfinite(v).all(), "bad forecast array")
    require(type(native_tail) is np.ndarray and native_tail.dtype == np.float64
            and native_tail.shape == (256,) and np.isfinite(native_tail).all()
            and (native_tail >= 0.).all() and (native_tail <= 1.).all(),
            "invalid native tail mass")
    # tail is a multiplier on the original residual mass, never a probability by itself.
    require((z["known"] >= 0).all() and (z["known"] <= seen.shape[1]).all()
            and (seen >= 0.).all() and (z["tail"] > 0.).all()
            and (z["choices"] >= -1).all() and (z["choices"] < z["known"][:, None]).all()
            and (np.abs(seen.sum(1)+z["tail"]*native_tail-1.) <= 2.e-8).all(), "invalid probabilities")
    require(not seen[np.arange(seen.shape[1]) >= z["known"][:, None]].any(),
            "future mass")


def words(x, y, a, ref, native_tail):
    """x and y are loss and correctness. a and ref are restored distributions."""
    for k in (a, ref):
        _law(k, native_tail)
    require(np.array_equal(a["known"], ref["known"])
            and a["known_mass"].shape == ref["known_mass"].shape, "changed inventory")
    for loss, hit in (x, y):
        require(loss.shape == hit.shape == (256,) and loss.dtype == np.float64 and
                hit.dtype == np.bool_ and np.isfinite(loss).all() and loss.min() >= -1.e-10,
                "invalid task result")
    diff = x[0]-y[0]
    h, b = x[1], y[1]
    tv = .5*(np.abs(a["known_mass"]-ref["known_mass"]).sum(1) + abs(a["tail"]-ref["tail"])*native_tail)
    flipped = a["winner"] != ref["winner"]
    require((flipped | (h == b)).all(), "changed correctness without changing word")
    def altered(l, r):
        return int(np.any(l != r, axis=1).sum())
    c, d = a["choices"], ref["choices"]
    residual = max(float(np.max(abs(a[k]-ref[k]))) for k in
                   ("novel_best", "normalization", "shifts"))
    return dict(greedy=int(flipped.sum()), lost=int((~h & b).sum()), fixed=int((h & ~b).sum()),
                choices=altered(c, d), sets=altered(np.sort(c, 1), np.sort(d, 1)),
                unseen=int((a["novel_winner"] != ref["novel_winner"]).sum()),
                peak_parameter=residual, peak_tv=float(tv.max()), mean_tv=float(tv.mean()),
                peak_loss=float(abs(diff).max()), mean_loss=float(diff.mean()))


def qualifies(d):
    return bool(d["peak_error"] <= 2.e-6 and d["changed"] == 0 and d["sets"] == 0
                and d["unseen"] == 0 and d["greedy"] == d["lost"] == d["fixed"] == 0
                and d["peak_tv"] <= 1.e-5 and d["peak_loss"] <= 2.e-5)


def check(row, n):
    ints = ("terms", "queries", "outside", "changed", "strict", "greedy", "lost", "fixed",
            "choices", "sets", "unseen")
    floats = ("peak_margin", "peak_error", "mean_error", "peak_parameter", "peak_tv",
              "mean_tv", "peak_loss", "mean_loss")
    require(set(row) == set(ints+floats)
            and all(type(row[k]) is int and row[k] >= 0 for k in ints)
            and all(type(row[k]) is float and isfinite(row[k]) and
                    (k == "mean_loss" or row[k] >= 0.) for k in floats), "invalid metrics")
    require(row["terms"] == 258*12288*n and row["queries"] == 258*n
            and row["outside"] <= row["terms"]
            and bool(row["outside"]) == (row["peak_error"] > 2.e-6)
            and row["strict"] <= row["changed"] <= row["queries"]
            and (row["strict"] > 0) == (row["peak_margin"] > 0.)
            and row["peak_margin"] <= 2.*row["peak_error"]
            and row["mean_error"] <= row["peak_error"] + 1.e-14
            and row["lost"]+row["fixed"] <= row["greedy"] <= 256*n
            and row["sets"] <= row["choices"] <= 256*n and row["unseen"] <= 256*n
            and abs(row["mean_loss"]) <= row["peak_loss"]+1.e-14
            and row["mean_tv"] <= row["peak_tv"]+1.e-14 <= 1.000001, "inconsistent metrics")


def summarize(rows):
    """Equal numbers of positions and products across the 64 histories."""
    require(len(rows) == 64 and all(set(r) == set(PAIRS) for r in rows), "incomplete roster")
    result = {}
    for name in PAIRS:
        terms = [r[name] for r in rows]
        for t in terms:
            check(t, 1)
        entry = {}
        for field in terms[0]:
            fn = max if field.startswith("peak_") else (
                (lambda v: fsum(v)/64.) if field.startswith("mean_") else sum)
            entry[field] = fn(t[field] for t in terms)
        check(entry, 64)
        result[name] = entry
    checks = {k: qualifies(result[k]) for k in ("B_M", "S_R")}
    return dict(comparisons=result, checks=checks, eligible=all(checks.values()))
