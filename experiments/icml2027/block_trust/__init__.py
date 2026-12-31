"""Prefix-causal block mixture evaluated from fixed teacher-forced losses."""

from math import log

import numpy as np

DOMAINS = ("english", "chinese", "math", "qa")
BLOCK = 32
COUNT = 59
DRAWS = 10000


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def joint(a, b):
    """Log loss of the equal-prior mixture from each expert's total loss."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    check(
        a.shape == b.shape
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and (a >= 0).all()
        and (b >= 0).all(),
        "invalid expert costs",
    )
    # Subtracting the smaller loss first also covers equal, extreme inputs.
    result = np.minimum(a, b) + (log(2.0) - np.log1p(np.exp(-np.abs(a - b))))
    check((result >= 0).all() and np.isfinite(result).all(), "invalid mixture")
    return result


def series(first, mean):
    """Last axis is (trained, vocabulary), middle axis is (4K,16K,gate)."""
    f, m = (np.asarray(x, np.float64) for x in (first, mean))
    check(
        f.shape == m.shape
        and f.ndim == 4
        and f.shape[1:] == (8, 3, 2)
        and (f <= BLOCK * m + 1e-10).all(),
        "unmatched or invalid block costs",
    )
    out = {}
    for name, row, scale in (("first", f, 1), ("all", m, BLOCK)):
        a, b = row[..., 0], row[..., 1]
        h = joint(a * scale, b * scale) / scale
        check(
            (h <= np.minimum(a, b) + log(2.0) / scale + 1e-11).all(),
            "mixture regret bound",
        )
        out[name] = np.stack((a, b, h), axis=-1)
    later = (BLOCK * out["all"] - out["first"]) / (BLOCK - 1)
    check((later >= -1e-10).all(), "negative later loss")
    out["later"] = later
    return out


def metrics(row):
    """All changes are paired. Positive reduction in loss favors the new method."""
    values = {}
    for j, name in enumerate(("short", "native", "cued")):
        trained, vocab, mixture = np.moveaxis(row[:, :, j], -1, 0)
        for key, z in (
            ("trained", trained),
            ("vocab", vocab),
            ("mixture", mixture),
            ("gain", trained - mixture),
            ("gain_over_vocab", vocab - mixture),
        ):
            values[name + "_" + key] = z
    for name in ("native", "cued"):
        for method in ("trained", "mixture"):
            values[name + "_context_" + method] = (
                values["short_" + method] - values[name + "_" + method]
            )
        delta = values[name + "_gain"] - values["short_gain"]
        check(
            np.allclose(
                delta,
                values[name + "_context_mixture"] - values[name + "_context_trained"],
                rtol=0,
                atol=1e-11,
            ),
            "unmatched controls",
        )
        values[name + "_context_change"] = delta
    values["joint_gain_over_native"] = values["native_trained"] - values["cued_mixture"]
    return values


def summary(first, mean):
    check(len(first) == len(mean) == COUNT * 4, "incomplete panel")
    ordered = series(first, mean)
    output = {}
    for part, costs in ordered.items():
        columns = metrics(costs)
        a = np.stack([c.mean(1) for c in columns.values()], axis=1)
        draws = np.zeros((DRAWS, len(columns)))
        rng = np.random.default_rng(42)
        probs = np.full(COUNT, 1 / COUNT)
        # Same ordered draws for all contrasts. Bound memory on shared CPU hosts.
        for start in range(0, DRAWS, 250):
            w = rng.multinomial(COUNT, probs, size=(250, 4))
            draws[start : start + 250] = w.reshape(250, -1) @ a / (4 * COUNT)
        intervals = np.quantile(draws, [0.025, 0.975], axis=0)
        domain = a.reshape(4, COUNT, -1).mean(axis=1)
        output[part] = {
            name: dict(
                estimate=float(a[:, j].mean()),
                ci95=intervals[:, j].tolist(),
                domains={d: float(domain[i, j]) for i, d in enumerate(DOMAINS)},
                positive=int((a[:, j] > 0).sum()),
                negative=int((a[:, j] < 0).sum()),
            )
            for j, name in enumerate(columns)
        }
    for name, val in output["all"].items():
        other = output["first"][name]["estimate"]
        other += (BLOCK - 1) * output["later"][name]["estimate"]
        check(abs(other / BLOCK - val["estimate"]) < 1e-10, "loss mismatch")
    return dict(
        documents=4 * COUNT,
        blocks=4 * COUNT * 8,
        targets=4 * COUNT * 8 * BLOCK,
        draws=DRAWS,
        seed=42,
        effects=output,
    )
