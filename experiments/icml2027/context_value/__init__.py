"""Paired 4K-to-16K language gains. Development only."""

import numpy as np

ARMS = ("F1", "F2", "H1", "H2")
DOMAINS = ("english", "chinese", "math", "qa")
COUNT = 59
DRAWS = 10000


def check(value, msg):
    if not value:
        raise ValueError(msg)


def effects(loss):
    """Axis order is arm, document, then prefix length. Preserve matching first."""
    n = np.asarray(loss, dtype=np.float64)
    check(n.shape == (4, len(DOMAINS) * COUNT, 2), "unpaired documents or readers")
    check(np.isfinite(n).all() and (n > 0).all(), "invalid causal losses")
    result = {}
    short, long = n[:, :, 0], n[:, :, 1]
    gap = short - long
    for i, arm in enumerate(ARMS):
        result[f"context_{arm}"] = gap[i]
    for first, second in ((0, 1), (2, 3), (0, 2), (1, 3)):
        k = f"{ARMS[second]}_vs_{ARMS[first]}"
        result[k + "_4k"] = short[first] - short[second]
        result[k + "_16k"] = long[first] - long[second]
        result[k + "_extra_context"] = gap[second] - gap[first]
    return result


def describe(loss):
    contrasts = effects(loss)
    # Within each replicate, keep the same resampled document IDs in every cell.
    # Pool 59 sources per domain. A document has one 256-token suffix.
    x = np.stack(list(contrasts.values()), axis=-1)
    shaped = x.reshape(len(DOMAINS), COUNT, -1)
    rng = np.random.default_rng(42)
    boot = np.zeros((DRAWS, x.shape[-1]), dtype=np.float64)
    for group in shaped:
        for start in range(0, DRAWS, 250):
            indices = rng.integers(COUNT, size=(min(250, DRAWS - start), COUNT))
            boot[start : start + len(indices)] += group[indices].mean(1) / len(DOMAINS)
    intervals = np.quantile(boot, [0.025, 0.975], axis=0)
    return {
        key: dict(
            mean=float(v.mean()),
            median=float(np.median(v)),
            interval=intervals[:, j].tolist(),
            positive=int((v > 0).sum()),
            negative=int((v < 0).sum()),
            domains=dict(zip(DOMAINS, shaped[:, :, j].mean(1).tolist(), strict=True)),
        )
        for j, (key, v) in enumerate(contrasts.items())
    }
