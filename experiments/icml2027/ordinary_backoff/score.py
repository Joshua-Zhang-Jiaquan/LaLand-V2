"""Run the full policy without extending the neural context."""
from math import log
import numpy as np

from confirmation_training.binding import bind
from suffix_cache import engine, oracle
from backoff_state import lookup
from backoff_shared import score as existing
from . import SOURCES, TOL, check


def roster(keys, shared):
    """The shared sources are excluded even though their shared suffix is later."""
    expected = [(d, i) for d in SOURCES for i in range(64)]
    check(list(keys) == expected and len(shared) == len(set(shared)) == 16
          and set(shared) <= set(expected) and all(type(x[1]) is int for x in [*keys, *shared])
          and all(sum(s[0] == d for s in shared) == 4 for d in SOURCES),
          "wrong common sources or ordering")
    indices = [j for j,k in enumerate(keys) if k not in shared]
    check(len(indices) == 240 and all(keys[j][0] == SOURCES[i//60] for i,j in enumerate(indices)),
          "wrong pairing strata")
    return indices


def lists(ids):
    """Index only the actual visible tokens. Recompute each ordered list by direct scans."""
    check(type(ids) is np.ndarray and ids.shape in ((4096,), (16384,))
          and ids.dtype == np.dtype("<u4") and int(ids.max()) < 248070, "invalid history")
    offset = len(ids)-256
    rows, small = engine.collect(ids), []
    index = lookup.Index(ids[:offset])
    for i, row in enumerate(rows, offset):
        check(index.position == i and row == oracle._scan(ids[:i]), "wrong four-ID list")
        group = existing.EMPTY if row else index.lookup()
        check(row or group == lookup.scan(ids[:i]), "wrong short-key list")
        small.append(group)
        index.append(int(ids[i]))
    return rows, small


def policy(ids, native):
    """Reuse all independent likelihood oracles with the correct position in each view."""
    def forecast(states, exact, short, pos):
        tracker, fixed, adaptive = states
        p = pos + len(ids) - 4096
        check(0 <= fixed.step == adaptive.step == pos-3840 < 256, "misaligned target")
        existing.empirical(short, p)
        return tracker.predict(exact, p), fixed.predict(exact, short), adaptive.predict(exact, short)

    y = tuple(map(int, ids[-256:]))
    rows, short = lists(ids)
    arr, err = bind(existing.score, forecast=forecast)(native, y, rows, short)
    check(np.isfinite(arr).all() and arr.shape == (5, 256) and np.min(arr) >= -TOL,
          "invalid conditional loss")
    if len(ids) == 4096:
        check(np.array_equal(existing.score(native, y, rows, short)[0], arr), "shared rule moved")
    # The guarantee holds separately at each of the three adaptive decisions.
    worst = np.cumsum(arr[[1,2,4]] - arr[[0,1,2]], axis=1).max(axis=1)
    check(float(np.max(worst)) <= log(2)+TOL, "excess loss from reset")
    counts = existing.activity(y, rows, short)
    stats = dict(four=counts["four_active"], short=counts["active_1"], hits=counts["covered"])
    return arr, np.array([err, *np.maximum(worst, 0.)]), stats


def one(doc, other, native):
    check(doc.shape == other.shape == (16384,) and doc.dtype == other.dtype == np.dtype("<u4")
          and native.shape == (256,) and native.dtype == np.float64, "invalid recipient or mate")
    replaced = np.concatenate([other[:-4096], doc[-4096:]])
    a, e1, n1 = policy(doc[-4096:], native)
    b, e2, n2 = policy(doc, native)
    c, e3, n3 = policy(replaced, native)
    check(np.array_equal(a[0], b[0]) and np.array_equal(a[0], c[0]), "different neural term")
    return np.vstack([a, b[4], c[4]]), np.max([e1,e2,e3], axis=0), [n1,n2,n3]
