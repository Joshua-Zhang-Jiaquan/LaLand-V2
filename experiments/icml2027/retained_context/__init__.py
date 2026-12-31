"""Paired progress and sensitivity across the same 256 capped development rows."""

import numpy as np

from window_gain import STRATA, require, fractions

FIRST = 8834
ANCHOR = 8954
STOP = 9728
END = 10882
WIDTH = 65536
BLOCK = 32
N = 64
METRICS = ("nll", "accuracy")
POSITIONS = {"all": 0, "first": 1, "later": 2}


def times(through):
    require(through in (STOP, END), "wrong intervention horizon")
    extra = (END,) if through == END else ()
    return (FIRST, ANCHOR, *range(9088, through + 1, 128), *extra)


def measure(rows, metric):
    """Return untransformed averages by domain, document, length and slot partition."""
    require(metric in METRICS, "unknown metric")
    is_loss = metric == "nll"
    key = "first" if is_loss else "first_accuracy"
    v = np.array(
        [[[r[s][metric], r[s][key]] for s in ("short", "long")] for r in rows],
        dtype=np.float64,
    )
    require(
        v.shape == (4 * N, 2, 2) and np.isfinite(v).all() and v.min() >= 0,
        "bad paired scores",
    )
    v = v.reshape(4, N, 2, 2)
    total, first = v[..., 0], v[..., 1]
    if not is_loss:
        counts = v * np.array([256, 8])
        require(
            np.abs(counts - counts.round()).max() < 1e-6 and v.max() <= 1,
            "accuracy does not correspond to integer target counts",
        )
    later = (total * BLOCK - first) / (BLOCK - 1)
    require(
        later.min() >= -1e-6 and (is_loss or later.max() <= 1),
        "invalid remaining positions",
    )
    return np.stack((total, first, later), axis=-1)


def matrix():
    rng = np.random.default_rng(42)
    return np.concatenate([fractions(N, rng) / 4 for _ in STRATA], axis=1)


def statistics(terms, weights):
    x = np.stack(list(terms.values()), axis=-1)
    require(
        x.shape == (4, N, len(terms)) and np.isfinite(x).all(),
        "invalid document estimates",
    )
    group = x.mean(axis=1)
    mean = group.mean(axis=0)
    omit_domain = (group.sum(axis=0) - group) / 3
    influence = np.abs((group[:, None, :] - x) / (4 * (N - 1))).max(axis=(0, 1))
    uncertainty = np.quantile(weights @ x.reshape(4 * N, -1), [0.025, 0.975], axis=0)
    return {
        k: dict(
            mean=float(mean[i]),
            ci95=uncertainty[:, i].tolist(),
            by_domain=dict(zip(STRATA, group[:, i].tolist(), strict=True)),
            omit_one_domain=[
                float(omit_domain[:, i].min()),
                float(omit_domain[:, i].max()),
            ],
            max_omit_one_document_shift=float(influence[i]),
        )
        for i, k in enumerate(terms)
    }


def estimates(v, metric, steps):
    """v uses dimensions time, domain, document, length. Keep raw levels in original units."""
    require(
        metric in METRICS
        and v.shape == (len(steps), 4, N, 2)
        and tuple(steps) == times(steps[-1])
        and np.isfinite(v).all(),
        "unmatched trajectory",
    )
    axis = (np.array(steps, dtype=float) - FIRST) * 1048576 / 1e9
    axis -= axis.mean()
    weight = axis / (axis @ axis)
    signed = -v if metric == "nll" else v
    progress = signed[-1] - signed[0]
    g = signed[..., 1] - signed[..., 0]
    change = g[-1] - g[0]
    require(
        np.allclose(change, progress[..., 1] - progress[..., 0], rtol=0, atol=1e-12),
        "context identity",
    )
    return dict(
        initial_short=v[0, ..., 0].copy(),
        initial_long=v[0, ..., 1].copy(),
        final_short=v[-1, ..., 0].copy(),
        final_long=v[-1, ..., 1].copy(),
        progress_short=progress[..., 0],
        progress_long=progress[..., 1],
        initial_context=g[0],
        final_context=g[-1],
        change=change,
        slope_per_billion=np.einsum("t,tdn->dn", weight, g),
    )


def contrast(one, two, metric):
    """Positive effects favor the residual read regardless of the raw metric's direction."""
    level = {"initial_short", "initial_long", "final_short", "final_long"}
    return {
        key: (
            one[key] - two[key]
            if key in level and metric == "nll"
            else two[key] - one[key]
        )
        for key in one
    }


def compare(values, steps):
    require(set(values) == {"F1", "F2", "H1", "H2"}, "incomplete comparison")
    weights = matrix()
    output = {}
    for metric in METRICS:
        groups = {}
        for slot, idx in POSITIONS.items():
            terms = {
                arm: estimates(x[metric][..., idx], metric, steps)
                for arm, x in values.items()
            }
            for family in ("F", "H"):
                terms[family + "2_vs_" + family + "1"] = contrast(
                    terms[family + "1"], terms[family + "2"], metric
                )
            groups[slot] = {
                arm: statistics(cols, weights) for arm, cols in terms.items()
            }
        output[metric] = groups
    main = output["nll"]["all"]
    a, b = main["F2"], main["F2_vs_F1"]
    both = all(a[key]["ci95"][0] > 0 for key in ("final_context", "change"))
    return dict(
        unit="document",
        draws=10000,
        seed=42,
        metric=output,
        f2_positive_level_and_change=both,
        f2_specific=bool(both and b["change"]["ci95"][0] > 0),
    )
