"""Paired sparse-cache effects on the fixed English and mathematics 131K panel.

All gains are NLL reductions in nats per target. Length compares 65,792 with
131,072, nominal uses 65,536, and swap replaces only the earliest 65,280.
Both directions of each reciprocal pair stay together through resampling.
"""

import numpy as np

POLICIES = ("fixed", "static", "posterior")
NEURAL = ("neural65", "neural131")
LAYOUT = {"en": 3, "math": 33}
DRAWS = 10000
TOL = 1e-12


def _check(base, values, old):
    for x, shape, dtype in (
        (base, (36, 2, 2, 256), np.float64),
        (values, (36, 2, 2, 4, 3, 256), np.float64),
        (old, (36, 2, 256), np.bool_),
    ):
        if (
            not isinstance(x, np.ndarray)
            or np.ma.isMaskedArray(x)
            or x.dtype != dtype
            or x.shape != shape
        ):
            raise ValueError("wrong dimensions or dtype for the paired panel")
        if dtype == np.float64 and (not np.isfinite(x).all() or x.min() < 0):
            raise ValueError("invalid negative log likelihood")


def _effects(base, values, old):
    result = {}
    scope = {"base": base[:, :, 0] - base[:, :, 1]}
    for j, policy in enumerate(POLICIES):
        scope[policy] = values[:, :, 0, 2, j] - values[:, :, 1, 2, j]
    for i, name in enumerate(NEURAL):
        z = {}
        for j, policy in enumerate(POLICIES):
            nominal, buffered, full, swap = np.moveaxis(values[:, :, i, :, j], 2, 0)
            z[policy + "_length"] = buffered - full
            z[policy + "_nominal"] = nominal - full
            z[policy + "_swap"] = swap - full
            z[policy + "_gain"] = base[:, :, i] - full
        fixed, static, posterior = np.moveaxis(values[:, :, i, 2], 2, 0)
        length = z["posterior_length"]
        z.update(
            over_fixed=fixed - posterior,
            over_static=static - posterior,
            extra=length - z["fixed_length"],
            older_correct=np.where(old, length, 0.0),
            remaining=np.where(old, 0.0, length),
        )
        result[name] = z
    result["scope"] = scope
    return result


def _counts(active):
    return dict(
        active_targets=int(active.sum()),
        active_recipients=int(active.any(2).sum()),
        active_pairs=int(active.any((1, 2)).sum()),
    )


def _cell(delta, draws):
    x = delta.mean(axis=(1, 2))
    omitted = (x.sum() - x) / (len(x) - 1)
    sampled = x[draws].mean(axis=1)
    return dict(
        mean=float(x.mean()),
        ci95=np.percentile(sampled, [2.5, 97.5]).tolist(),
        by_domain=dict(en=float(x[:3].mean()), math=float(x[3:].mean())),
        omit_pair=[float(omitted.min()), float(omitted.max())],
        positives=int((x > TOL).sum()),
        negatives=int((x < -TOL).sum()),
        ties=int((np.abs(x) <= TOL).sum()),
        **_counts(np.abs(delta) > TOL),
    )


def _table(effects, draws):
    for k in NEURAL:
        v = effects[k]
        if not np.array_equal(v["older_correct"] + v["remaining"], v["posterior_length"]):
            raise ValueError("unmatched contribution denominator")
    return {k: {name: _cell(x, draws) for name, x in block.items()} for k, block in effects.items()}


def summarize(base, values, old, previous=None):
    """Return aggregate scores and optional later-minus-earlier changes.

    Supply FP64 NLLs [36 pairs, 2 recipients, 2 neural widths, 256 targets].
    Order the English pairs before math, then neural widths 65K and 131K.
    For values, insert [65,536, 65,792, 131,072, exchanged] and
    [fixed, static, posterior] before targets. The Boolean old flag [36,2,256]
    marks an accepted full-cache winner with the right ID at offset <65,280.
    This flag is shared by all readers and checkpoints.
    The caller authenticates the registered order, labels and successor flags.

    The scope contrasts subtract the 131K neural loss from the 65K neural loss
    at identical full cache or without cache. Contributions keep all targets
    in the denominator. Active counts require any absolute target effect above
    1e-12. Signs apply the same tolerance to pair means after pooling directions.
    """
    _check(base, values, old)
    if previous is not None:
        if not isinstance(previous, tuple) or len(previous) != 3:
            raise ValueError("expected a previous (base, values, old) tuple")
        _check(*previous)
        if not np.array_equal(old, previous[2]):
            raise ValueError("history-only older-successor flags changed")
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.column_stack(
        [rng.integers(3, size=(DRAWS, 3)), 3 + rng.integers(33, size=(DRAWS, 33))]
    )
    try:
        with np.errstate(over="raise", invalid="raise"):
            current = _effects(base, values, old)
            out = dict(
                pairs=36,
                parents=72,
                targets=18432,
                cluster_counts=dict(LAYOUT),
                seed=42,
                draws=DRAWS,
                tolerance=TOL,
                old_coverage=_counts(old),
                scores=_table(current, draws),
            )
            if previous is not None:
                before = _effects(*previous)
                change = {
                    k: {name: x - before[k][name] for name, x in block.items()}
                    for k, block in current.items()
                }
                out["change"] = _table(change, draws)
    except FloatingPointError as exc:
        raise ValueError("invalid paired calculation") from exc
    return out
