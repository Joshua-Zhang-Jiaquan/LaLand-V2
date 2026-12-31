"""Paired contrasts on a single fixed panel. One cluster per reciprocal pair."""

import numpy as np

from .members import require, LANGUAGES, CLASSES
from window_gain import fractions, summary


def split(x):
    """The 13 channels are S, S_off, S_zero, then L, L_off, C, C_off, C_zero twice."""
    require(
        x.shape == (40, 13, 256) and np.isfinite(x).all() and (x >= 0).all(),
        "bad scores",
    )
    s, off, s0 = x[:, 0], x[:, 1], x[:, 2]
    terms = {}
    raw = dict(short=s, short_off=off, short_zero=s0)
    for name, j in (("original", 3), ("donated", 8)):
        l, lo, c, co, c0 = (x[:, i] for i in range(j, j + 5))
        raw.update(
            {
                name + "_" + n: t
                for n, t in zip(
                    ("long", "long_off", "counter", "counter_off", "counter_zero"),
                    (l, lo, c, co, c0),
                    strict=True,
                )
            }
        )
        g = s - l
        residual = s0 - c0
        terms[name] = dict(
            gain=g,
            copy=g - (off - lo),
            address=co - lo,
            linear=off - co - residual,
            residual=residual,
            live_address=c - l,
            fixed_pair=s - c,
        )
    terms["identity"] = {
        k: terms["original"][k] - terms["donated"][k] for k in terms["original"]
    }
    require(
        np.allclose(terms["identity"]["gain"], x[:, 8] - x[:, 3], atol=1e-12, rtol=0),
        "donor sign mismatch",
    )
    for values in terms.values():
        for names in (
            ("copy", "address", "linear", "residual"),
            ("fixed_pair", "live_address"),
        ):
            require(
                np.allclose(
                    sum(values[k] for k in names), values["gain"], atol=1e-12, rtol=0
                ),
                "decomposition drift",
            )
    return {
        **raw,
        **{
            a + "_" + tag: effect for a, d in terms.items() for tag, effect in d.items()
        },
    }


def signed_sums(v):
    sums = np.zeros(1, dtype=np.float64)
    for item in v:
        sums = np.concatenate((sums + item, sums - item))
    return sums


def sign_sensitivity(pairs):
    require(pairs.shape == (2, 10) and np.isfinite(pairs).all(), "wrong panel")
    a, b = (signed_sums(x) for x in pairs)
    threshold = abs(float(pairs.sum()))
    count = int(np.count_nonzero(np.abs(a[:, None] + b[None, :]) >= threshold - 1e-12))
    return dict(extreme=count, assignments=2**20, two_sided=count / 2**20)


def analyze(x, flags, labels, reference):
    require(
        flags.shape == (40, 5, 8) and flags.dtype == np.bool_ and len(labels) == 40,
        "unpaired interventions",
    )
    require(
        reference.shape == (40, 2) and np.isfinite(reference).all(),
        "missing CPU comparison",
    )
    effects = split(x)
    parity = {}
    for j, name in enumerate(("short", "original_long")):
        drift = effects[name].mean(1) - reference[:, j]
        parity[name] = dict(
            mean=float(drift.mean()),
            mean_absolute=float(abs(drift).mean()),
            maximum=float(abs(drift).max()),
        )
    check = all(
        p["mean_absolute"] <= 0.02 and p["maximum"] <= 0.1 for p in parity.values()
    )
    rng = np.random.default_rng(42)
    weights = [fractions(10, rng) for _ in LANGUAGES]
    result = {}
    for name, part in (
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ):
        means = {
            k: y.reshape(40, 8, 32)[:, :, part].mean((1, 2)) for k, y in effects.items()
        }
        cluster = np.stack(list(means.values()), -1).reshape(2, 10, 2, -1).mean(2)
        boot = sum(w @ block for w, block in zip(weights, cluster, strict=True)) / 2
        result[name] = {
            k: summary(cluster[:, :, i], boot[:, i], LANGUAGES)
            for i, k in enumerate(means)
        }
    primary = effects["identity_gain"].reshape(2, 10, 2, 256).mean((2, 3))
    groups = {}
    for label in CLASSES:
        active = np.array([t["kind"] == label for t in labels])
        groups[label] = dict(
            n=int(active.sum()),
            means=(
                {
                    k: float(v[active].mean())
                    for k, v in effects.items()
                    if k.endswith("_gain")
                }
                if active.any()
                else {}
            ),
        )
    require(sum(v["n"] for v in groups.values()) == 40, "incomplete membership")
    flag_keys = (
        "short_support",
        "original_changed",
        "original_support",
        "donated_changed",
        "donated_support",
    )
    support = {k: int(flags[:, i].sum()) for i, k in enumerate(flag_keys)}
    return dict(
        eligible_interpretation=check,
        rows=40,
        blocks=320,
        targets=10240,
        clusters=20,
        seed=42,
        bootstrap=10000,
        sign_reference=sign_sensitivity(primary),
        positive_clusters=int((primary > 0).sum()),
        effects=result,
        membership=groups,
        blocks_with=support,
        cpu_minus_training=parity,
    )
