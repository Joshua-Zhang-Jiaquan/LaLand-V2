"""Paired document contrasts for the exploratory first-read comparison.

The native 16K decision uses two Bonferroni one-sided percentile bounds.
It is conditional on one development panel and training seed. The remaining
intervals are pointwise. Disabling correction does not undo its training effects.
"""

from math import isfinite

import numpy as np
from window_gain import DRAWS, STRATA, fractions, require, summary

HEADS = ("native", "no_pointer")
MODES = ("one", "live", "off")
SCORES = MODES + tuple(k + "_no_pointer" for k in MODES)
CONTRASTS = {"trained": ("one", "live"), "same_reads": ("one", "off"),
             "immediate": ("off", "live")}


def _validate(rows):
    require(type(rows) is list and len(rows) == 256, "expected 256 paired documents")
    for i, r in enumerate(rows):
        require(
            type(r) is dict and set(r) == {"domain", "id", "short", "long"}
            and type(r["domain"]) is str and r["domain"] == STRATA[i // 64]
            and type(r["id"]) is int and r["id"] == i % 64,
            "missing or reordered document",
        )
        for w in ("short", "long"):
            x = r[w]
            require(
                type(x) is dict and x.keys() == set(SCORES)
                and all(type(v) is float and isfinite(v) and v > 0 for v in x.values()),
                "expected six positive finite losses",
            )


def _columns(rows):
    values = {}
    for head, suffix in zip(HEADS, ("", "_no_pointer"), strict=True):
        for w in ("short", "long"):
            for k in MODES:
                values[head, w, k] = np.array([r[w][k + suffix] for r in rows]).reshape(4, 64)
            for k, (a, b) in CONTRASTS.items():
                values[head, w, k] = values[head, w, a] - values[head, w, b]
        # Lower NLL is better, whereas a larger reduction from context is better.
        for k in MODES:
            values[head, "gain", k] = values[head, "short", k] - values[head, "long", k]
        for k in CONTRASTS:
            values[head, "gain", k] = values[head, "long", k] - values[head, "short", k]
    return values


def _bootstrap(values):
    # One set of 10,000 draws for all heads, lengths, treatments and ratios.
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.zeros((DRAWS, len(values)))
    for data in np.stack(tuple(values.values()), axis=-1):
        draws += fractions(64, rng) @ data
    draws /= len(STRATA)
    require(np.isfinite(draws).all(), "nonfinite resampled loss")
    return dict(zip(values, draws.T, strict=True))


def _level(x):
    return dict(mean=float(x.mean()),
                by_domain=dict(zip(STRATA, x.mean(axis=1).tolist(), strict=True)))


def _primary(values, draws):
    # Average the paired numerator before dividing by the relevant baseline.
    # Both numerator and denominator vary together in every resample.
    def ratio(effect, baseline, key, q):
        a, b = ("native", "long", effect), ("native", "long", baseline)
        numerator, denominator = values[a], values[b]
        mean = 100 * numerator.mean() / denominator.mean()
        by_domain = 100 * numerator.mean(axis=1) / denominator.mean(axis=1)
        boot = 100 * draws[a] / draws[b]
        require(isfinite(mean) and np.isfinite(by_domain).all() and np.isfinite(boot).all(),
                "nonfinite percentage")
        return dict(mean=float(mean), by_domain=dict(zip(STRATA, by_domain.tolist(), strict=True)),
                    **{key: float(np.quantile(boot, q, method="linear"))})

    retained = ratio("same_reads", "one", "lower95", .025)
    degradation = ratio("immediate", "live", "upper95", .975)
    return dict(retained_percent=retained, degradation_percent=degradation,
                passes=retained["lower95"] > 0 and degradation["upper95"] < .10)


def compare(rows):
    """Return aggregate NLL levels, paired benefits and the joint native 16K rule."""
    _validate(rows)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            values = _columns(rows)
            draws = _bootstrap(values)
            heads = {}
            for h in HEADS:
                heads[h] = {}
                for w in ("short", "long", "gain"):
                    heads[h][w] = dict(
                        levels={k: _level(values[h, w, k]) for k in MODES},
                        contrasts={k: summary(values[h, w, k], draws[h, w, k], STRATA)
                                   for k in CONTRASTS},
                    )
            return dict(documents=len(rows), heads=heads, primary=_primary(values, draws))
    except FloatingPointError as exc:
        raise ValueError("unrepresentable first-read estimate") from exc
