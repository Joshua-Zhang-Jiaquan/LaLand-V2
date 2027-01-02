"""Independent checks on the native suffix and both prefix dictionaries."""

from hashlib import sha256

import numpy as np

LONG, SHORT, TAIL, V = 16384, 4096, 256, 248070
_NATIVE = ("y", "target", "old_target", "high", "next", "pred", "entropy",
           "total", "top_id", "top_lp")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _array(a, shape, dtype):
    check(isinstance(a, np.ndarray) and not np.ma.isMaskedArray(a)
          and a.shape == shape and a.dtype == dtype, "invalid array shape or dtype")
    return np.asarray(a)


def sequence(x):
    x = _array(x, (LONG,), np.int32)
    check(x.min() >= 0 and x.max() < V, "invalid token ID")
    return x


def _same(x, y, field):
    check(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes(),
          "different " + field)


def _record(x, r):
    n = len(x)
    cuts = np.arange(n-TAIL, n)
    rows = np.arange(TAIL)
    check(str(r["fingerprint"]) == sha256(np.ascontiguousarray(x, "<u4")).hexdigest(),
          "wrong source fingerprint")
    flag = np.asarray(r["support_without_labels"])
    check(flag.shape == () and flag.dtype == np.bool_ and bool(flag), "unverified support")
    first = np.sort(np.unique(x[:-1], return_index=True)[1]).astype(np.int32)
    words = x[first]
    known = np.searchsorted(first, cuts, side="left").astype(np.int32)
    for name, expected in (("first", first), ("words", words), ("nknown", known), ("y", x[-TAIL:])):
        _same(r[name], expected, name)
    rank = np.full(V, -1, np.int32)
    rank[words] = np.arange(len(words))
    for name in ("target", "high", "next", "unseen_best", "old_target", "entropy", "total"):
        a = _array(r[name], (TAIL,), np.float32 if name == "old_target" else np.float64)
        check(np.isfinite(a).all(), "nonfinite " + name)
    check(np.max(abs(r["total"]-1.)) <= 2e-10 and np.all(r["target"] <= r["high"])
          and np.all(r["high"] <= 0.) and np.all(r["entropy"] >= 0.), "bad native law")
    for name, shape, dtype in (("pred", (TAIL,), np.int32), ("unseen_id", (TAIL,), np.int32),
                               ("top_id", (TAIL, 16), np.int32)):
        a = _array(r[name], shape, dtype)
        check(a.min() >= 0 and a.max() < V, "invalid " + name)
    lp = _array(r["top_lp"], (TAIL, 16), np.float64)
    check(np.isfinite(lp).all() and np.all(np.diff(lp, axis=1) <= 0)
          and np.all(np.diff(np.sort(r["top_id"], axis=1), axis=1) > 0)
          and np.array_equal(lp[:, 0], r["high"]) and np.array_equal(lp[:, 1], r["next"]),
          "bad native ranking")
    # The native top-two call can select another exactly tied maximum.
    top = r["top_id"] == r["pred"][:, None]
    check(np.all((top & (lp == lp[:, :1])).any(1) | (~top.any(1) & (lp[:, -1] == lp[:, 0]))),
          "wrong native tie")
    winner = rank[r["unseen_id"]]
    check(np.all((winner < 0) | (winner >= known)) and np.all(r["unseen_best"] <= r["high"]),
          "invalid unseen winner")
    dictionary = _array(r["dictionary"], (TAIL, len(words)), np.float32)
    missing = np.empty(TAIL)
    for j, width in enumerate(known):
        active = dictionary[j, :width]
        check(np.isfinite(active).all() and np.all(active <= np.float32(r["high"][j]))
              and np.isneginf(dictionary[j, width:]).all(), "invalid dictionary mask")
        missing[j] = 1.-np.exp(active, dtype=np.float64).sum()
    truth = rank[r["y"]]
    old = (truth >= 0) & (truth < known)
    check(np.array_equal(dictionary[rows[old], truth[old]], r["target"][old].astype(np.float32))
          and np.all(r["target"][~old] <= r["unseen_best"][~old]), "target outside its support")

    ids = _array(r["token"], (TAIL, 24), np.int32)
    dist = _array(r["distance"], ids.shape, np.int32)
    spans = _array(r["length"], ids.shape, np.int16)
    support = _array(r["support"], ids.shape, np.float64)
    a, b = np.nonzero(spans)
    pos = cuts[a] - dist[a, b]
    check(np.all((spans >= 0) & (spans <= 96)) and np.all(dist[a, b] > 0)
          and np.all(pos >= spans[a, b]) and np.array_equal(x[pos], ids[a, b]),
          "noncausal lexical position")
    col = rank[ids[a, b]]
    check(np.all((col >= 0) & (col < known[a])) and np.isfinite(support).all()
          and np.array_equal(dictionary[a, col], support[a, b].astype(np.float32)),
          "incorrect support scores")
    return rank, missing, ~old


def _novel(r, novel, rank, missing, new):
    for field, ref in (("native", "target"), ("unseen", "unseen_best"), ("winner", "unseen_id"),
                       ("high", "high"), ("entropy", "entropy"), ("y", "y")):
        _same(novel[field], r[ref], field)
    tail = _array(novel["missing"], (TAIL,), np.float64)
    check(np.allclose(missing, tail, rtol=0., atol=2.e-10), "incorrect missing mass")
    label = _array(novel["label"], (TAIL,), np.int32)
    p = _array(novel["p"], (TAIL, 400), np.float64)
    top = _array(novel["top"], p.shape, np.int32)
    peak = _array(novel["peak"], p.shape, np.float32)
    moments = _array(novel["moments"], (*p.shape, 4), np.float32)
    check(np.array_equal(label >= 0, new) and label.min() >= -1 and label.max() < 400
          and (p[new, label[new]] > 0.).all(), "wrong novelty labels")
    active = p > 0
    check(np.isfinite(moments).all() and np.all(p >= 0.) and np.max(abs(p.sum(1)-1.)) <= 2.e-10
          and np.array_equal(active, np.isfinite(peak)) and np.array_equal(active, top >= 0)
          and np.all(peak.max(1) == 0.) and top.max() < V, "incorrect novelty groups")
    a, b = np.nonzero(active)
    col = rank[top[a, b]]
    check(np.all((col < 0) | (col >= r["nknown"][a]))
          and np.array_equal(np.where(peak == 0, top, V).min(1), r["unseen_id"]),
          "known word in novelty group")


def _shared_scores(r, short):
    # Candidate columns may move when earlier matches become visible. Compare
    # repeated IDs across both lists at native precision, before FP32 storage.
    ids, scores = [], []
    for row in (r, short):
        ids.extend((np.where(row["length"] > 0, row["token"], -1), row["top_id"],
                    row["unseen_id"][:, None], row["y"][:, None]))
        scores.extend((row["support"], row["top_lp"], row["unseen_best"][:, None],
                       row["target"][:, None]))
    ids = np.column_stack(ids)
    order = np.argsort(ids, axis=1)
    ids = np.take_along_axis(ids, order, axis=1)
    bits = np.take_along_axis(np.column_stack(scores), order, axis=1).view(np.uint64)
    same = (ids[:, 1:] == ids[:, :-1]) & (ids[:, 1:] >= 0)
    check(not ((bits[:, 1:] != bits[:, :-1]) & same).any(), "different shared native scores")


def verify_short(x, r, bits4, novel16, short, bits_short):
    """Return True on agreement with an authenticated independent short capture."""
    x = sequence(x)
    a = _array(bits4, (SHORT, 640), np.uint16)
    b = _array(bits_short, a.shape, np.uint16)
    check(np.array_equal(a, b), "different short hidden states")
    for part in np.split(a, 16):
        check(not np.any((part & 0x7f80) == 0x7f80), "nonfinite short hidden states")
    rank, missing, new = _record(x, r)
    _record(x[-SHORT:], short)
    for k in _NATIVE:
        _same(r[k], short[k], k)
    _shared_scores(r, short)
    mapped = rank[short["words"]]
    check(np.all(mapped >= 0), "short words absent from long dictionary")
    for j, k in enumerate(short["nknown"]):
        cols = mapped[:k]
        check(np.all(cols < r["nknown"][j]), "short word absent from long prefix")
        _same(r["dictionary"][j, cols], short["dictionary"][j, :k], "shared word probabilities")
    # A short unseen winner either remains unseen or moves into the long dictionary.
    col = rank[short["unseen_id"]]
    moved = (col >= 0) & (col < r["nknown"])
    check(np.all(r["unseen_best"] <= short["unseen_best"])
          and np.array_equal(r["unseen_id"][~moved], short["unseen_id"][~moved])
          and np.array_equal(r["unseen_best"][~moved], short["unseen_best"][~moved])
          and np.array_equal(r["dictionary"][moved, col[moved]],
                             short["unseen_best"][moved].astype(np.float32)),
          "inconsistent unseen winner after changing tape")
    _novel(r, novel16, rank, missing, new)
    return True
