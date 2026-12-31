"""Paired gains across a language-skewed panel of within-member continuations."""

import numpy as np

from .panel import require, SIZE, LANGUAGES
from window_gain import fractions

DRAWS = 10000
NAMES = ("F2_8954", "F1_8954", "F2_8834")
CONDITIONS = ("S", "L", "C", "G")


def weights(parents):
    parents = np.asarray(parents)
    require(
        parents.shape == (SIZE,)
        and np.issubdtype(parents.dtype, np.integer)
        and (parents >= 0).all()
        and not (set(parents[:2]) & set(parents[2:])),
        "invalid pairing",
    )
    rng = np.random.default_rng(42)
    result = []
    for sub, n in ((parents[:2], 2), (parents[2:], 11)):
        unique, inverse = np.unique(sub, return_inverse=True)
        require(len(unique) == n, "changed grouping")
        # Raw member frequency is proportional to the number of times the
        # enclosing row was drawn. Every member in a cluster stays together.
        count = fractions(n, rng)[:, inverse]
        result.append(count / count.sum(1, keepdims=True) * len(sub) / SIZE)
    w = np.concatenate(result, axis=1)
    require(
        np.allclose(w.sum(1), 1.0) and np.allclose(w[:, :2].sum(1), 2 / SIZE),
        "wrong language weighting",
    )
    return w


def contrasts(values):
    # Each row is 4 conditions by 2 readout modes by 256 targets.
    require(
        values.shape == (SIZE, 4, 2, 256)
        and np.isfinite(values).all()
        and (values >= 0).all(),
        "wrong document losses",
    )
    result = {}
    for channel, kind in enumerate(("live", "disabled")):
        s, l, c, g = [values[:, j, channel] for j in range(4)]
        row = dict(
            short=s,
            full=l,
            local_addresses=c,
            cued=g,
            context=s - l,
            address=c - l,
            fixed_pair=s - c,
            cued_gain=l - g,
            cued_context=s - g,
        )
        require(
            np.allclose(
                row["context"], row["address"] + row["fixed_pair"], atol=1e-12, rtol=0
            )
            and np.allclose(
                row["context"] + row["cued_gain"],
                row["cued_context"],
                atol=1e-12,
                rtol=0,
            ),
            "failed context identity",
        )
        result.update({kind + "_" + k: v for k, v in row.items()})
    return result


def interaction(a, b):
    require(a.keys() == b.keys(), "different estimands")
    result = {}
    for k in a:
        smaller = k.endswith(("_short", "_full", "_local_addresses", "_cued"))
        result[k] = b[k] - a[k] if smaller else a[k] - b[k]
    return result


def estimates(terms, draws):
    output = {}
    for part, sl in (
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ):
        docs = np.stack(
            [
                value.reshape(SIZE, 8, 32)[:, :, sl].mean((1, 2))
                for value in terms.values()
            ],
            1,
        )
        intervals = np.quantile(draws @ docs, (0.025, 0.975), axis=0)
        data = {}
        for i, key in enumerate(terms):
            x = docs[:, i]
            data[key] = dict(
                mean=float(x.mean()),
                ci95=intervals[:, i].tolist(),
                english=float(x[:2].mean()),
                chinese=float(x[2:].mean()),
                positive=int((x > 0).sum()),
                negative=int((x < 0).sum()),
                tied=int((x == 0).sum()),
            )
        output[part] = data
    return output


def analyze(scores, parents):
    require(set(scores) == set(NAMES), "wrong model inventory")
    w = weights(parents)
    conditions = {name: contrasts(scores[name]) for name in NAMES}
    for other in NAMES[1:]:
        conditions[NAMES[0] + "_vs_" + other] = interaction(
            conditions[NAMES[0]], conditions[other]
        )
    return dict(
        cluster_draws=DRAWS,
        seed=42,
        language_weights=dict(zip(LANGUAGES, [2, 22], strict=True)),
        estimates={k: estimates(t, w) for k, t in conditions.items()},
    )
