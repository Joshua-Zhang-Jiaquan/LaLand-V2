"""Case-free normalization and zero-clipping sensitivity for the registered NLL family.

The document-level error e bounds every cell's probability by the forecast total
and hence by 1+e. Its NLL must be at least -log1p(e), up to the specified 1e-14
arithmetic allowance. This is a necessary check conditional on authenticating
the totals upstream. It cannot certify that a particular total was measured.
"""

from fractions import Fraction
from math import inf, nextafter

import numpy as np

from . import CONTRASTS, MODES, PAIRS, VIEWS

__all__ = ("audit",)

_RATIONALE = (
    "Each target mass is bounded by its nonnegative forecast total, at most 1+e "
    "for the measured mode and document error e. Each zero-clipping lift is "
    "therefore at most log1p(e)+1e-14 nats. Signed changes use the paired lifts "
    "of the supplied FP64 cells. Each stratified replicate averages four "
    "within-domain means, each between its domain minimum and maximum. The "
    "larger absolute endpoint bounds the change of every replicate mean. "
    "The bound is rounded outward from exact arithmetic. Independent FP64 "
    "reductions and differences can vary by roundoff. The bound does not "
    "cover standardized statistics, confidence limits or decisions."
)


def _array(x, shape):
    if type(x) is not np.ndarray or x.dtype != np.float64 or x.shape != shape:
        raise ValueError("expected an aligned FP64 array")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite audit input")


def _lifts(x):
    # Preserve every representable negative, even when raw and clipped means
    # round to the same value. Only the negative cells need rational arithmetic.
    return np.array(
        [
            sum((Fraction.from_float(-float(v)) for v in row[row < 0]), Fraction()) / 256
            for row in x
        ],
        dtype=object,
    )


def _effects(values, *, cells):
    """Mirror query_blend._family's loss orientation and order of aggregation."""
    rows = []
    for i, pair in enumerate(PAIRS):
        if pair is None:
            delta = rows[1] - rows[0 if i == 5 else 3]
        else:
            before, after = pair
            delta = values[before] - values[after]
            if cells:
                delta = delta.mean(axis=1)
        rows.append(delta)
    return rows


def _bound(changes):
    # Each of the four strata contributes exactly 16 of the 64 resampled
    # documents. Repeating a stratum's extremizer 16 times attains its endpoint.
    domains = [changes[j::4] for j in range(4)]
    low = sum(map(min, domains)) / 4
    high = sum(map(max, domains)) / 4
    exact = max(abs(low), abs(high))
    value = float(exact)
    return nextafter(value, inf) if Fraction.from_float(value) < exact else value


def audit(losses, errors):
    """Audit raw (18,64,256) NLLs and measured (2,64) max absolute mass errors.

    The caller supplies VIEWS and MODES in their registered order, with aligned
    documents alternating English, Chinese, math and QA. A plain array carries
    no view labels. Each change is clamped minus raw, in the signed loss
    orientation. Only aggregate JSON values leave this read-only diagnostic.
    """
    _array(losses, (18, 64, 256))
    _array(errors, (2, 64))
    if np.any(errors < 0.0) or np.any(errors > 5e-6):
        raise ValueError("normalization error outside published tolerance")
    floor = -np.log1p(errors) - 1e-14
    for (mode, _), x in zip(VIEWS, losses, strict=True):
        if np.any(x.min(axis=1) < floor[MODES.index(mode)]):
            raise ValueError("loss below measured normalization bound")
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return _summary(losses, errors)
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError("unsafe loss reduction") from exc


def _summary(losses, errors):
    raw = dict(zip(VIEWS, losses, strict=True))
    clamped = {key: np.maximum(x, 0.0) for key, x in raw.items()}
    lifts = {key: _lifts(x) for key, x in raw.items()}
    views = []
    for key, x in raw.items():
        views.append(
            dict(
                mode=key[0],
                path=key[1],
                negative_count=int(np.count_nonzero(x < 0.0)),
                raw_mean=float(x.mean(axis=1).mean()),
                clamped_mean=float(clamped[key].mean(axis=1).mean()),
                mean_lift=float(sum(lifts[key]) / 64),
            )
        )
    contrasts = []
    for label, before, after, changes in zip(
        CONTRASTS,
        _effects(raw, cells=True),
        _effects(clamped, cells=True),
        _effects(lifts, cells=False),
        strict=True,
    ):
        contrasts.append(
            dict(
                contrast=label,
                raw_mean=float(before.mean()),
                clamped_mean=float(after.mean()),
                change=float(sum(changes) / 64),
                replicate_bound=_bound(changes),
            )
        )
    return dict(
        views=views,
        contrasts=contrasts,
        negative_count=sum(r["negative_count"] for r in views),
        min_raw_loss=float(losses.min()),
        max_mass_error=float(errors.max()),
        max_mean_lift=max(r["mean_lift"] for r in views),
        max_document_mean_lift=float(max(map(max, lifts.values()))),
        max_abs_point_change=max(abs(r["change"]) for r in contrasts),
        replicate_bound=max(r["replicate_bound"] for r in contrasts),
        rationale=_RATIONALE,
    )
