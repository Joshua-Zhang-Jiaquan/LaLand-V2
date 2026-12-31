"""Independent audit of the current endpoint. No training inputs or report I/O."""

import math
import numpy as np


def _require(test, message):
    if not test:
        raise ValueError(message)


def _average(a, b):
    # Preserve exact ties. Evaluate ordinary cases in probability space and
    # switch to log-space arithmetic only near one or toward underflow.
    x = a.copy()
    distinct = a != b
    large = distinct & (np.maximum(a, b) > 700.0)
    small = distinct & (np.maximum(a, b) < 1e-6)
    middle = distinct & ~(small | large)
    x[middle] = -np.log((np.exp(-a[middle]) + np.exp(-b[middle])) / 2)
    x[small] = -np.log1p((np.expm1(-a[small]) + np.expm1(-b[small])) / 2)
    x[large] = math.log(2) - np.logaddexp(-a[large], -b[large])
    return x


def _counts():
    # Count sampled indices instead of gathering a 10,000 x 36 loss matrix.
    rng = np.random.default_rng(42)
    d = np.arange(10000)[:, None]
    columns = []
    for n in (3, 33):
        indices = rng.integers(0, n, size=(10000, n))
        columns.append(np.bincount((d * n + indices).ravel(), minlength=n * 10000).reshape(-1, n))
    return np.hstack(columns).astype(np.float64)


def _confirm(data, cell, counts):
    paired = np.array([math.fsum(row.ravel()) / row.size for row in data])
    bounds = np.percentile((counts @ paired) / 36, [2.5, 97.5])
    expected = [paired.mean(), *bounds, paired[:3].mean(), paired[3:].mean()]
    _require(
        set(cell) == {"mean", "ci95", "by_domain"}
        and set(cell["by_domain"]) == {"en", "math"}
        and type(cell["ci95"]) is list
        and len(cell["ci95"]) == 2,
        "estimate schema",
    )
    reported = [cell["mean"], *cell["ci95"], cell["by_domain"]["en"], cell["by_domain"]["math"]]
    _require(
        all(type(v) in (int, float) and math.isfinite(v) for v in reported)
        and np.allclose(reported, expected, rtol=1e-12, atol=2e-12),
        "paired estimate",
    )
    return bool(bounds[0] > 0), float(np.max(np.abs(reported - np.asarray(expected))))


def verify(raw, short, changed, summary):
    """Check six current estimates across three slot groups and all decision bits.

    Only the current endpoint is audited. Inputs must be independently
    authenticated before calling. No per-case data are returned.
    """
    try:
        return _check(raw, short, changed, summary)
    except (KeyError, TypeError, IndexError, OverflowError) as error:
        raise ValueError("invalid scope summary") from error


def _check(raw, short, changed, summary):
    for arr, shape in ((raw, (36, 2, 2, 4, 8, 32)), (short, (36, 2, 8, 32))):
        _require(
            isinstance(arr, np.ndarray)
            and arr.shape == shape
            and arr.dtype == np.float64
            and np.isfinite(arr).all()
            and arr.min() >= 0,
            "invalid likelihoods",
        )
    _require(
        isinstance(changed, np.ndarray)
        and changed.dtype == np.bool_
        and changed.shape == (36, 2, 2, 8),
        "invalid address mask",
    )
    for k, v in dict(
        pairs=36,
        recipients=72,
        targets_per_view=18432,
        pair_counts={"en": 3, "math": 33},
        seed=42,
        draws=10000,
    ).items():
        _require(type(summary[k]) is type(v) and summary[k] == v, "population")
    current = summary["current"]
    a, b, deployed = raw[:, :, :, 0], raw[:, :, :, 1], raw[:, :, :, 2]
    _require(not ((a != b) & ~changed[..., None]).any(), "unchanged pair")
    for i, name in enumerate(("original", "donated")):
        recorded = current["addresses"][name]["changed_blocks"]
        _require(
            type(recorded) is int and recorded == np.count_nonzero(changed[:, :, i]),
            "changed count",
        )
    mixed = _average(a, b)
    native = mixed[:, :, 0]
    complete = _average(short, deployed[:, :, 0])
    gates = dict(
        original_global_gain=a[:, :, 0] - native,
        original_restricted_gain=b[:, :, 0] - native,
        original_short_gain=short - native,
        mixed_identity=mixed[:, :, 1] - native,
    )
    cells = dict(
        **gates, original_complete_fp32=complete, original_complete_fp32_gain=complete - native
    )
    counts = _counts()
    bits = {}
    worst = 0.0
    for stage, start, end in (("all", 0, 32), ("first", 0, 1), ("later", 1, 32)):
        for key, values in cells.items():
            cell = current["effects"][stage][key]
            passes, error = _confirm(values[..., start:end], cell, counts)
            worst = max(worst, error)
            if stage == "all" and key in gates:
                _require((cell["ci95"][0] > 0) == passes, "lower-bound sign")
                bits[key] = passes
    bits["joint"] = all(bits.values())
    bits["mixing"] = bits["original_global_gain"] and bits["original_restricted_gain"]
    bits["extension"] = bits["original_short_gain"] and bits["mixed_identity"]
    observed = current["criteria"]
    _require(
        set(observed) == set(bits) and all(observed[k] is v for k, v in bits.items()),
        "decision drift",
    )
    return dict(verified_estimates=18, criteria=bits, max_abs_error=worst)
