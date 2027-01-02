"""Vocabulary movement and label alignment for paired, pointer-free forecasts."""
from itertools import combinations
from math import gcd, log1p

import numpy as np

__all__ = ["terms"]


def _validate(r, intact, donor, labels, absent):
    arrays = r, intact, donor, labels, absent
    if not all(type(x) is np.ndarray for x in arrays):
        raise ValueError("expected plain NumPy arrays")
    if r.ndim != 2 or not all(r.shape):
        raise ValueError("expected nonempty token and vocabulary axes")
    n, v = r.shape
    if (any(x.dtype != np.float32 or x.shape != (n, v) for x in arrays[:3])
            or labels.dtype != np.int64 or labels.shape != (n,)
            or absent.dtype != np.bool_ or absent.shape != (v,) or not absent.any()
            or labels.min() < 0 or labels.max() >= v):
        raise ValueError("invalid logits, labels or absent mask")
    # Allow disjoint slices of the same allocation and noncontiguous views.
    for x in arrays:
        strides = [abs(s) for s, size in zip(x.strides, x.shape) if size > 1]
        if any(s == 0 or s % x.itemsize for s in strides):
            raise ValueError("overlapping or non-element strides")
        if len(strides) == 2:
            a, b = strides
            d = gcd(a, b)
            if b // d < n and a // d < v:
                raise ValueError("overlapping logit entries")
    try:
        if any(np.shares_memory(a, b, max_work=1024) for a, b in combinations(arrays, 2)):
            raise ValueError("inputs must not overlap")
    except np.TooHardError as exc:
        raise ValueError("could not establish disjoint inputs") from exc


def _distribution(row):
    """Return centered logits, probabilities and log normalizer, all in FP64."""
    z = row.astype(np.float64)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite active logits")
    top = int(z.argmax())
    z -= z[top]
    p = np.exp(z)
    # Sum the non-maximum terms separately when one probability is almost one.
    p[top] = 0.
    rest = float(p.sum())
    p[top] = 1.
    p /= 1. + rest
    if p.min() <= 0 or abs(p.sum() - 1.) > 2e-13:
        raise ValueError("full positive FP64 vocabulary support required")
    return z, p, log1p(rest)


def _contrast(baseline, other, y):
    r, p, zr = baseline
    x, q, zx = _distribution(other)
    x -= r
    # Derivatives of log p_t(y) for logits r + t * (x - r), at t=0 and t=1.
    diff = x[y] - x
    alignment = float(p @ diff)
    end = float(q @ diff)
    # x now becomes log(q / p). The conditional gain is evaluated directly.
    x -= zx - zr
    gain = float(x[y])
    # KL(p || q) = sum p * (expm1(x) - x). Retain small quadratic terms.
    # For very large positive x use q - p * (1 + x) to avoid overflow.
    large = x > 600.
    np.minimum(x, 600., out=diff)
    np.expm1(diff, out=diff)
    diff -= x
    diff *= p
    if large.any():
        diff[large] = q[large] - p[large] * (1. + x[large])
    kl = float(diff.sum())
    tol = 2e-12
    if not (kl >= -tol and abs(gain - (alignment - kl)) <= tol
            and end - tol <= gain <= alignment + tol):
        raise ArithmeticError("inconsistent gain, KL or concavity")
    return gain, alignment, kl


def terms(r, intact, donor, labels, absent):
    """Return read-only FP64 [token, intervention, vocabulary subset, metric].

    Interventions are intact and donor relative to r. Subsets are all IDs and
    IDs absent from both openings. Metrics are gain, alignment and forward KL
    in nats. A target outside the absent subset contributes three exact zeros
    there. Average over the original positions, including those zeros.

    Inputs must be disjoint NumPy arrays. Logits are FP32 [n,v], labels are
    int64 [n], absent is bool [v]. Exclude padded vocabulary columns upstream.
    """
    _validate(r, intact, donor, labels, absent)
    result = np.zeros((len(labels), 2, 2, 3), dtype=np.float64)
    full = absent.all()
    with np.errstate(under="ignore", over="raise", invalid="raise", divide="raise"):
        for i, label in enumerate(labels):
            y = int(label)
            base = _distribution(r[i])
            for k, x in enumerate((intact, donor)):
                result[i, k, 0] = _contrast(base, x[i], y)
            if full:
                result[i, :, 1] = result[i, :, 0]
            elif absent[y]:
                target = int(np.count_nonzero(absent[:y]))
                base = _distribution(r[i, absent])
                for k, x in enumerate((intact, donor)):
                    result[i, k, 1] = _contrast(base, x[i, absent], target)
    result.flags.writeable = False
    return result
