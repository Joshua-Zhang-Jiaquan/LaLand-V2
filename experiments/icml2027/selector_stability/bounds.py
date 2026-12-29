"""Partially identify a gated sum of token loss differences from the original document sum."""

import math
from typing import NamedTuple
import numpy as np

BETA = 0.5


class Limits(NamedTuple):
    lower: float
    upper: float
    miss_penalty: float
    supported: int
    wrong_mass: float
    address_ceiling: float


def capacity(log_k, budget):
    """Upper bound on recoverable reduction within one group of slots.

    c(k,l) = log(1-k+k*exp(l)) is increasing in k and convex in l>=0
    with c(k,0)=0. Hence sum c(k_i,l_i) <= c(max k_i, sum l_i).
    """
    if not len(log_k) or budget == 0:
        return 0.0
    a = float(log_k.max())
    return max(0.0, min(budget, float(np.logaddexp(math.log1p(-math.exp(a)), a + budget))))


def bound(total, matched, keep, delta, native_sum):
    """Inputs are active slot arrays and *sums*, never the per-suffix mean loss.

    U_i = -log(1 - .5 (M_i - A_i)), k_i = .5 A_i exp(U_i).
    d_i = U_i - log(1-k_i+k_i*exp(l_i)), for native loss l_i >= 0.
    The second term vanishes on unsupported slots. The receipt fixes its
    document sum, so bounding each complementary group's share bounds d.
    """
    m = np.asarray(total, dtype=np.float64)
    a = np.asarray(matched, dtype=np.float64)
    gate = np.asarray(keep)
    if not (
        m.ndim == 1
        and m.size
        and gate.shape == a.shape == m.shape
        and gate.dtype == bool
        and np.all((m >= 0) & (m <= 1 + 1e-12) & (a >= 0) & (a <= m + 1e-12))
        and math.isfinite(delta)
        and math.isfinite(native_sum)
        and native_sum >= 0
    ):
        raise ValueError("invalid slot masses, decision mask or aggregate log loss")
    u = -np.log1p(-BETA * np.maximum(m - a, 0.0))
    supported = a > 0
    log_k = np.full(len(a), -np.inf)
    log_k[supported] = np.log(a[supported]) - math.log(2.0) + u[supported]
    reduction = float(u.sum()) - delta
    accepted = capacity(log_k[gate & supported], native_sum)
    rejected = capacity(log_k[~gate & supported], native_sum)
    cap = capacity(log_k[supported], native_sum)
    tol = max(1e-9, 64 * math.ulp(float(native_sum)))
    if reduction < -tol or reduction > cap + tol:
        raise ValueError("reported loss incompatible with original address mixture")
    reduction = min(max(0.0, reduction), cap)
    ceiling = float(u[gate].sum())
    if gate.all():
        lo = hi = float(delta)
    elif not gate.any():
        lo = hi = 0.0
    else:
        lo = ceiling - min(reduction, accepted)
        hi = ceiling - max(0.0, reduction - rejected)
    return Limits(
        lo,
        hi,
        float(u[gate & ~supported].sum()),
        int((gate & supported).sum()),
        float((m - a)[gate].sum()),
        ceiling,
    )
