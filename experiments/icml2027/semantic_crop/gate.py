"""Support-aware confidence share for the long dictionary with a short semantic store."""

import numpy as np

from . import check


def share(q, d, parent, lag, rows, *, length=16384, width=4096, suffix=256, missing=.5):
    """Return the original ratio wherever defined, plus the verified old-only mask.

    q and d are confidence-weighted and dot-product probabilities for the same
    already seen residual words. lag is the distance to each word's most recent
    occurrence before that prediction. rows indexes the accepted suffix.
    """
    check(all(type(k) is int for k in (length, width, suffix)) and
          0 < suffix < width <= length <= 16384, "invalid support geometry")
    check(type(missing) is float and missing in (0., .5, 1.), "unsupported convention")
    check(isinstance(rows, np.ndarray) and rows.ndim == 1 and rows.dtype.kind in "iu"
          and np.all((0 <= rows) & (rows < suffix)), "invalid suffix position")
    check(isinstance(lag, np.ndarray) and lag.dtype.kind in "iu" and lag.shape == rows.shape,
          "invalid distance array")
    for a in (q, d, parent):
        check(isinstance(a, np.ndarray) and a.shape == rows.shape and a.dtype == np.float64
              and np.isfinite(a).all() and np.all((0. <= a) & (a <= 1.+1.e-10)),
              "invalid address or parent probability")
    check((parent > 0.).all(), "missing lexical parent")
    pos = length-suffix+rows.astype(np.int64)
    check(np.all((1 <= lag) & (lag <= pos)), "word has no strictly earlier occurrence")
    absent = pos-lag.astype(np.int64) < length-width
    check(np.array_equal(absent, q == 0.) and np.array_equal(absent, d == 0.),
          "semantic support disagrees with last occurrence")
    return np.divide(q, q+d, out=np.full_like(q, missing), where=~absent), absent
