"""Descriptive concentration of intact F2 gains on the existing training panel."""

from math import fsum, log, log1p

import numpy as np

import guard_stats

TOL = 1e-12
MATERIAL = 1e-4
TARGETS = 256


def _total(deltas):
    """Accumulate paired differences before any conversion to per-target nats."""
    return np.fromiter((fsum(x) for x in deltas.reshape(-1, TARGETS)), dtype=np.float64).reshape(
        deltas.shape[:-1]
    )


def _blend(gain, prior):
    """log(1 - prior + prior exp(gain)), preserving exact ties and rare hits."""
    small = gain <= 0.5
    result = np.empty_like(gain)
    result[small] = np.log1p(prior * np.expm1(gain[small]))
    result[~small] = np.logaddexp(log1p(-prior), log(prior) + gain[~small])
    return result


def _endpoints(values, child):
    """Mix probabilities of complete 256-target sequences independently of token weights."""
    b, f, s = values[..., 1, 2, :], values[..., 2, 2, :], child[..., 0, :]
    x, y = _total(b - f), _total(b - s)
    beta = 2.0**-0.25
    r = 1 - beta
    both = np.maximum(x, y) + _blend(-np.abs(x - y), 0.5)
    # M/U = (1+V/U)/2. Center U and V on the larger of B and F so
    # two large common gains need never be subtracted to form this ratio.
    shared = log(beta) - np.maximum(x, 0.0)
    u = np.logaddexp(shared, log(r) + np.minimum(x, 0.0))
    v = np.logaddexp(shared, log(r) + np.where(x > 0, _total(f - s), y))
    return dict(
        guarded=_blend(both, r),
        full_budget=_blend(x, r),
        strict_budget=_blend(y, r),
        original=_blend(x, 0.5),
        strict=_blend(y, 0.5),
        over_full_budget=_blend(v - u, 0.5),
    )


def _summary(gain):
    """Recipient risks precede averaging directions for pair concentration."""
    harm = np.maximum(0.0, -gain)
    pairs = gain.mean(axis=1)
    ranked = np.sort(pairs)
    positive = ranked[ranked > TOL]
    mass = fsum(positive)
    best = fsum(ranked[:-1]) / 35
    total = fsum((gain * TARGETS).flat)
    return dict(
        recipients=gain.size,
        total_nats=total,
        mean=total / (72 * TARGETS),
        regressions=int((harm > TOL).sum()),
        material_harms=int((harm > MATERIAL).sum()),
        max_positive_increase=float(harm.max()),
        mean_positive_increase=fsum(harm.flat) / 72,
        positives=int(positive.size),
        negatives=int((pairs < -TOL).sum()),
        ties=int((np.abs(pairs) <= TOL).sum()),
        median=float(np.median(pairs)),
        mean_without_best=best,
        mean_without_top_three=fsum(ranked[:-3]) / 33,
        top_one_share=fsum(positive[-1:]) / mass if mass else None,
        top_three_share=fsum(positive[-3:]) / mass if mass else None,
        omit_pair=[best, fsum(ranked[1:]) / 35],
        by_domain=dict(en=fsum(pairs[:3]) / 3, math=fsum(pairs[3:]) / 33),
    )


def summarize(values, original, child, strict, guarded):
    """Use guard_stats inputs in authenticated F2 order. Return no row-level scores."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            effects, gains, _ = guard_stats._effects(values, original, child, strict, guarded)
            seq = _endpoints(values, child)
            tokens = dict(
                guarded=gains["recipient"],
                original=gains["original"],
                strict=gains["strict"],
                full_budget=effects["over_buffer"] - effects["over_full_budget"],
                strict_budget=effects["over_buffer"] - effects["over_strict_budget"],
                over_full_budget=effects["over_full_budget"],
            )
            errors = {k: float(np.max(np.abs(_total(tokens[k]) - v))) for k, v in seq.items()}
            if max(errors.values()) > guard_stats.PREFIX:
                raise ValueError("sequence likelihood disagrees with token gains")
            return dict(
                pairs=36,
                recipients=72,
                targets=72 * TARGETS,
                cluster_counts=dict(en=3, math=33),
                tolerance=TOL,
                material_threshold=MATERIAL,
                max_sequence_error_nats=errors,
                scores={
                    width: {k: _summary(v[:, :, i] / TARGETS) for k, v in seq.items()}
                    for i, width in enumerate(("neural65", "neural131"))
                },
            )
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("nonfinite concentration diagnostic") from exc
