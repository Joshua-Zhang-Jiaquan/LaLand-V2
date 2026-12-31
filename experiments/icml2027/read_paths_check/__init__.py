"""NumPy-only independent replay of the second-query factorial experiment."""

import numpy as np

STRATA = {"en": 16, "zh": 7, "math": 16, "qa": 16}
PAIRS = sum(STRATA.values())
WIDTHS = ("16384", "65536")
HEADS = ("live", "off")
PATHS = ("linear", "sparse", "pointer")
DRAWS = 10_000
TOL = 1e-12


def require(valid, message):
    if not valid:
        raise ValueError(message)


def decompose(loss):
    """Compute Harsanyi dividends by Möbius inversion on the last axis.

    The value of a coalition is the gain relative to mask 0. Splitting each
    dividend equally among its members gives their Shapley contributions.
    No permutation enumeration or trained reader is used.
    """
    require(
        loss.shape[-1] == 8 and np.isfinite(loss).all() and loss.min() >= 0,
        "bad factorial scores",
    )
    dividends = loss[..., :1] - loss
    for bit in (1, 2, 4):
        for mask in range(8):
            if mask & bit:
                dividends[..., mask] -= dividends[..., mask ^ bit]
    result = {"total": loss[..., 0] - loss[..., 7]}
    for i, name in enumerate(PATHS):
        bit = 1 << i
        result[name] = sum(
            dividends[..., s] / s.bit_count() for s in range(1, 8) if s & bit
        )
        result["without_" + name] = loss[..., 7 - bit] - loss[..., 7]
    residual = sum(result[name] for name in PATHS) - result["total"]
    require(np.abs(residual).max() <= TOL, "per-target efficiency failed")
    return result


def pair_means(x):
    """Keep both members of each pair together, separating 8 and 248 slots."""
    blocks = x.reshape(PAIRS, 16, 32)
    return {
        "all": blocks.mean((1, 2)),
        "first": blocks[:, :, 0].mean(1),
        "later": blocks[:, :, 1:].mean((1, 2)),
    }


def resample():
    # Sample the original integer indices directly. Reuse across every contrast.
    rng = np.random.default_rng(42)
    start = 0
    indices = []
    for n in STRATA.values():
        indices.append(rng.choice(np.arange(start, start + n), (DRAWS, n)))
        start += n
    return np.column_stack(indices)


def summarize(series):
    """One vector of length 55 per statistic. Linear interpolation of order statistics."""
    values = np.stack(list(series.values()), axis=1)
    require(values.shape[0] == PAIRS and np.isfinite(values).all(), "invalid pairs")
    indices = resample()
    sample = np.empty((DRAWS, values.shape[1]))
    for i in range(0, DRAWS, 64):
        sample[i : i + 64] = values[indices[i : i + 64]].mean(1)
    sample.sort(axis=0)
    limits = []
    for q in (0.025, 0.975):
        loc = q * (DRAWS - 1)
        i = int(loc)
        limits.append(sample[i] + (loc - i) * (sample[i + 1] - sample[i]))
    domains = {}
    offset = 0
    for group, n in STRATA.items():
        domains[group] = values[offset : offset + n].mean(0)
        offset += n
    return {
        key: {
            "mean": float(values[:, col].mean()),
            "ci95": [float(q[col]) for q in limits],
            "by_domain": {d: float(v[col]) for d, v in domains.items()},
        }
        for col, key in enumerate(series)
    }


def reconstruct(x, native):
    """Pair measurements *before* estimation, preserving cross-width dependence."""
    require(
        x.shape == (PAIRS, 2, 2, 8, 2, 256)
        and native.shape == (PAIRS, 2, 2, 2, 256)
        and np.array_equal(x[:, :, :, :4, 1], x[:, :, :, 4:, 1]),
        "wrong layout or pointer leakage",
    )
    series = {}
    levels = {}
    worst = 0.0
    for h, mode in enumerate(HEADS):
        for w, width in enumerate(WIDTHS):
            v = x[:, :, w, :, h].swapaxes(-1, -2)
            levels.setdefault(width, {})[mode] = v.mean((0, 1, 2)).tolist()
            effects = decompose(v)
            error = sum(effects[p] for p in PATHS) - effects["total"]
            worst = max(worst, float(np.abs(error).max()))
            for path, rows in effects.items():
                for part, pairs in pair_means(rows).items():
                    series[mode + "_" + width, part, path] = pairs
                    if w == 1:
                        series[mode + "_extra", part, path] = (
                            pairs - series[mode + "_" + WIDTHS[0], part, path]
                        )
        deployed = native[:, :, :, h].astype(np.float64)
        for name, rows in (
            ("mid", deployed[:, :, 0]),
            ("long", deployed[:, :, 1]),
            ("gain_16", deployed[:, :, 0] - deployed[:, :, 1]),
        ):
            for part, pairs in pair_means(rows).items():
                series["reference_" + mode, part, name] = pairs
    summaries = summarize(series)
    effects, prior = {}, {}
    for (scope, part, name), row in summaries.items():
        if scope.startswith("reference_"):
            dest = prior.setdefault(scope[10:], {})
        else:
            dest = effects.setdefault(scope, {})
        dest.setdefault(part, {})[name] = row
    primary = ("live_65536", "live_extra")
    decision = all(effects[k]["all"]["linear"]["ci95"][0] > 0 for k in primary)
    return {
        "attribution": effects,
        "losses": levels,
        "linear_length_criterion_met": decision,
        "parents": 2 * PAIRS,
        "pairs": PAIRS,
        "targets": 2 * PAIRS * 256,
    }, prior, worst
