"""Aggregate pointer-off association diagnostics on the fixed F2 development panel.

The caller authenticates the 20 adjacent reciprocal pairs, ordered ten English
then ten Chinese, and the same 256 targets per recipient. Full views use the
same forced recent pages and two queries. Short is matched_remote channel 1,
the native two-query crop of 262,144 positions including the targets. The full
native forced channels are 9 and 16. All five scores disable the direct pointer.
"""

from hashlib import sha256

import numpy as np


COLUMNS = (
    "native_intact",
    "native_exchanged",
    "factorized_intact",
    "factorized_exchanged",
    "short",
)
PRIMARY = ("intact_gain", "interaction")
DRAWS, SEED = 10000, 42


def _check(x, shape, dtype):
    if not (
        isinstance(x, np.ndarray)
        and not np.ma.isMaskedArray(x)
        and x.shape == shape
        and x.dtype == dtype
        and np.isfinite(x).all()
        and (x >= 0).all()
    ):
        raise ValueError(
            "expected complete nonnegative finite recipient NLLs in panel order"
        )


def _digest(x):
    # Preserve all bits independently of host byte order and strides.
    return sha256(
        x.astype(x.dtype.newbyteorder("<"), copy=False).tobytes(order="C")
    ).hexdigest()


def _weights():
    # Match remote_effect. Sample the entire English stratum before Chinese.
    rng = np.random.Generator(np.random.PCG64(SEED))
    counts = np.zeros((DRAWS, 20))
    for start in (0, 10):
        sampled = rng.integers(10, size=(DRAWS, 10)) + start
        np.add.at(counts, (np.arange(DRAWS)[:, None], sampled), 1)
    return counts


def _estimates(levels, counts):
    ni, nd, pi, pd, short = np.moveaxis(levels, -1, 0)
    native, factor = nd - ni, pd - pi
    terms = dict(
        intact_gain=ni - pi,
        interaction=factor - native,
        short_minus_factorized=short - pi,
        factorized_exchange=factor,
        native_exchange=native,
    )
    cells = dict(zip(COLUMNS, np.moveaxis(levels, -1, 0), strict=True))
    cells.update(terms)
    # Each row contains reciprocal pair means. Both directions always travel together.
    pair = np.stack([value.mean(axis=1) for value in cells.values()], axis=1)
    draws = (counts @ pair) / 20
    low, high = np.quantile(draws, [0.025, 0.975], axis=0, method="linear")
    rows = {
        key: dict(
            mean=float(pair[:, j].mean()),
            by_domain=dict(
                en=float(pair[:10, j].mean()), zh=float(pair[10:, j].mean())
            ),
            ci95=[float(low[j]), float(high[j])],
        )
        for j, key in enumerate(cells)
    }
    report = dict(
        levels={k: rows[k] for k in COLUMNS},
        effects={k: rows[k] for k in terms},
    )
    return report, {k: draws[:, j] for j, k in enumerate(cells) if k in PRIMARY}


def _summarize(levels, counts):
    results, estimates = _estimates(levels, counts)
    effects = results["effects"]
    errors = np.stack([estimates[k] - effects[k]["mean"] for k in PRIMARY])
    maxima = np.max(np.abs(errors), axis=0)
    radius = float(np.quantile(maxima, 0.95, method="linear"))
    for k in PRIMARY:
        center = effects[k]["mean"]
        effects[k]["simultaneous95"] = [center - radius, center + radius]
        if not np.isfinite(effects[k]["simultaneous95"]).all():
            raise ValueError("unrepresentable confidence bounds")
    return dict(
        parents=40,
        pairs=20,
        targets=40 * 256,
        cluster_counts=dict(en=10, zh=10),
        draws=DRAWS,
        seed=SEED,
        levels_sha256=_digest(levels),
        radius95=radius,
        both_positive=all(effects[k]["simultaneous95"][0] > 0 for k in PRIMARY),
        **results,
    )


def summarize(levels):
    """Use private float64 (20, 2, 5) means over all targets in COLUMNS order.

    Only the two all-target primaries receive simultaneous intervals. A positive
    interaction alone cannot demonstrate an intact-history advantage. Bootstrap
    uncertainty is conditional on this panel and checkpoint.
    """
    _check(levels, (20, 2, 5), np.float64)
    try:
        with np.errstate(over="raise", invalid="raise"):
            return _summarize(levels, _weights())
    except FloatingPointError as exc:
        raise ValueError("unrepresentable paired NLLs") from exc


def slot_report(scores):
    """Extend the aggregate with descriptive first and later slots in each block.

    Scores are private float32 (20, 2, 5, 256) NLLs ordered by pair, recipient,
    column and target. Digests use C-order little-endian array bytes. No pair,
    direction or target values are exported.
    """
    _check(scores, (20, 2, 5, 256), np.float32)
    scores = np.ascontiguousarray(scores)
    counts = _weights()
    result = _summarize(scores.mean(axis=-1, dtype=np.float64), counts)
    result["scores_sha256"] = _digest(scores)
    blocks = scores.reshape(20, 2, 5, 8, 32)
    slots = {}
    for key, section in (("first", slice(1)), ("later", slice(1, None))):
        subset = blocks[..., section]
        means = subset.mean(axis=(-2, -1), dtype=np.float64)
        estimates, _ = _estimates(means, counts)
        slots[key] = dict(targets=40 * 8 * subset.shape[-1], **estimates)
    result["slots"] = slots
    return result
