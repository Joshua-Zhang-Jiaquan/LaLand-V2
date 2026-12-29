"""Factorial contrasts after stratified document resampling with common draws."""

from itertools import combinations, product
import numpy as np

DRAWS = 10_000
FULL = ("flat", "ar", "loop")
SLOTS = (17, 21, 25, 26, 27, 28, 29, 30)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def design(full):
    """Return fixed cells and marginal, interaction and simple contrasts.

    Increasing an indicator means H/L to flat, masked to AR or zero to two state updates.
    """
    names = FULL if full else FULL[1:]
    slots = SLOTS if full else SLOTS[:4]
    cells = dict(zip(slots, product((0, 1), repeat=len(names)), strict=True))
    out = {}
    for order in range(1, len(names) + 1):
        for axes in combinations(range(len(names)), order):
            label = ":".join(names[j] for j in axes)
            scale = 2 ** (order - len(names))
            out[label] = [
                float(np.prod([2 * row[j] - 1 for j in axes]) * scale) for row in cells.values()
            ]
    for j, name in enumerate(names):
        for i, left in cells.items():
            if not left[j]:
                continue
            right = tuple(0 if k == j else a for k, a in enumerate(left))
            ref = slots[list(cells.values()).index(right)]
            out[f"{name}-{i}-{ref}"] = [float((n == i) - (n == ref)) for n in slots]
    return cells, out


def resample(values, weights=None, *, seed, draws=DRAWS):
    """Values are per-document means [cell,stratum,document]. Weights are fixed exposures."""
    a = np.asarray(values, dtype=np.float64)
    check(a.ndim == 3 and min(a.shape) > 0 and np.all(np.isfinite(a)), "invalid cell means")
    k, b, n = a.shape
    w = np.ones((b, n)) if weights is None else np.asarray(weights, dtype=np.float64)
    check(w.shape == (b, n) and np.isfinite(w).all() and (w > 0).all(), "invalid exposure")
    total = (a * w).sum(axis=(1, 2)) / w.sum()
    rng = np.random.default_rng(seed)
    num = np.zeros((k, draws))
    denom = np.zeros(draws)
    for s in range(b):
        # Each row is a bootstrap replicate. One document contributes all its queries.
        ix = rng.integers(n, size=(draws, n))
        counts = np.bincount((ix + n * np.arange(draws)[:, None]).ravel(), minlength=n * draws)
        mass = counts.reshape(draws, n) * w[s]
        num += a[:, s, :] @ mass.T
        denom += mass.sum(1)
    return total, num / denom


def contrasts(terms, total, samples):
    coeff = np.asarray(list(terms.values()), dtype=np.float64)
    check(
        coeff.ndim == 2
        and total.shape == (coeff.shape[1],)
        and samples.ndim == 2
        and samples.shape[0] == len(total)
        and np.all(coeff.sum(1) == 0)
        and np.isfinite(total).all()
        and np.isfinite(samples).all(),
        "unpaired contrasts",
    )
    ci = np.quantile(coeff @ samples, [0.025, 0.975], axis=1)
    return {
        key: dict(estimate=float(v), ci95=ci[:, i].tolist())
        for i, (key, v) in enumerate(zip(terms, coeff @ total, strict=True))
    }
