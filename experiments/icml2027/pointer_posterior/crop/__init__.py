"""Paired context comparisons for identical readers and continuations."""

import numpy as np
from window_gain import fractions, summary
from donor_65.members import LANGUAGES, require
from donor_65.aggregate import sign_sensitivity
from ..probability import trajectory

RULES = ("native", "cued", "static", "reset", "posterior")


def values(x):
    require(
        x.shape == (40, 6, 8, 32)
        and x.dtype == np.float64
        and np.isfinite(x).all()
        and x.min() >= -1e-10,
        "paired suffixes",
    )
    blocks = [trajectory(t[0], t[1])[0] for t in x]
    r = {k: np.stack([x[k] for x in blocks]) for k in RULES[1:]}
    require(
        np.array_equal(r["static"][:, :, 0], r["reset"][:, :, 0]), "noncausal restart"
    )
    return dict(native=x[:, 4], **r)


def contrasts(short, long, crop):
    a, b = values(short), values(long)
    require(
        crop.shape == (40, 8, 32) and np.isfinite(crop).all() and crop.min() >= -1e-10,
        "4K control",
    )
    delta = {k: a[k] - b[k] for k in RULES}
    result = dict(crop4=crop)
    for k in RULES:
        result["loss16_" + k] = a[k]
        result["loss65_" + k] = b[k]
        result["gain16_" + k] = crop - a[k]
        result["gain65_" + k] = crop - b[k]
        result["length_" + k] = delta[k]
        result["extra_" + k] = delta[k] - delta["native"]
        result["dominance_" + k] = b["native"] - b[k]
    result["mix_by_length"] = delta["static"] - delta["cued"]
    result["reset_by_length"] = delta["reset"] - delta["static"]
    for label, r in [("16", a), ("65", b)]:
        result["mix_advantage" + label] = r["cued"] - r["static"]
        result["reset_advantage" + label] = r["static"] - r["reset"]
    return result


def report(short, long, crop):
    rec = contrasts(short, long, crop)
    rng = np.random.default_rng(42)
    w = [fractions(10, rng) for _ in LANGUAGES]
    results = {}
    grouped = (
        np.stack(list(rec.values()), axis=-1)
        .reshape(2, 10, 2, 8, 32, -1)
        .mean((2, 3, 4))
    )
    sims = sum(x @ y for x, y in zip(w, grouped, strict=True)) / 2
    for j, key in enumerate(rec):
        x = grouped[:, :, j]
        results[key] = dict(
            **summary(x, sims[:, j], LANGUAGES),
            positive=int((x > 1e-12).sum()),
            negative=int((x < -1e-12).sum()),
            tied=int((np.abs(x) <= 1e-12).sum()),
        )
    passes = lambda k: results[k]["ci95"][0] > 0
    return dict(
        split="development",
        suffixes=40,
        targets=10240,
        paired_units=20,
        draws=10000,
        seed=42,
        domains=list(LANGUAGES),
        primary="length_static",
        primary_sign=sign_sensitivity(grouped[:, :, list(rec).index("length_static")]),
        absolute={k: passes("length_" + k) for k in RULES},
        relative={k: passes("length_" + k) and passes("extra_" + k) for k in RULES[1:]},
        results=results,
    )
