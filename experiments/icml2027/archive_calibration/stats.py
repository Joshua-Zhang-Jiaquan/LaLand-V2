"""Resample reciprocal pairs together within each language."""

import numpy as np

from short_report_262 import GROUPS, require
from window_gain import fractions

from . import AUDITS, COUNTS, LEVELS, REFERENCES, VIEWS, decisions


def level(x):
    mean = x.reshape(2, -1).mean(1)
    return dict(mean=float(x.mean()), by_domain=dict(zip(GROUPS, mean.tolist(), strict=True)))


def parts(delta, support):
    return dict(supported=level(delta*support), unsupported=level(delta*~support))


def paired(matrix):
    require(matrix.shape == (20, 3) and matrix.dtype == np.float64 and np.isfinite(matrix).all(),
            "expected twenty paired effects")
    rng = np.random.Generator(np.random.PCG64(42))
    boot = (fractions(10, rng) @ matrix[:10] + fractions(10, rng) @ matrix[10:]) / 2
    errors = np.abs(boot-matrix.mean(0))
    radius = float(np.quantile(errors.max(1), .95))
    sd = boot.std(0, ddof=1)
    constant = (np.ptp(matrix.reshape(2, 10, 3), axis=1) == 0).all(0)
    sd[constant | (sd <= 1e-15)] = 0.
    z = np.divide(errors, sd, out=np.zeros_like(errors), where=sd > 0)
    critical = float(np.quantile(z.max(1), .95))
    effects = {}
    for j, k in enumerate(REFERENCES):
        x = matrix[:, j]
        positive = int((x > 1e-12).sum())
        removed = min(positive, 3)
        mu, scale = float(x.mean()), float(sd[j])
        effects[k] = dict(
            level(x), scale=scale, ci95=np.quantile(boot[:, j], [.025, .975]).tolist(),
            band95=[mu-critical*scale, mu+critical*scale],
            sensitivity95=[mu-radius, mu+radius], better=positive,
            worse=int((x < -1e-12).sum()), tied=int((np.abs(x) <= 1e-12).sum()),
            median=float(np.median(x)), excluded=removed,
            trimmed=float(np.sort(x)[:20-removed].mean()))
    return dict(critical=critical, radius=radius, contrasts=effects, decision=decisions(effects))


def summarize(records):
    require(len(records) == 40, "wrong cohort")
    losses, flags, work, audits = zip(*records, strict=True)
    x, flags, audits = map(np.stack, (losses, flags, audits))
    require(x.shape == (40, 5, 256) and x.dtype == np.float64 and np.isfinite(x).all()
            and x.min() >= 0 and flags.shape == (40, 3, 256) and flags.dtype == np.bool_
            and audits.shape == (40, 3, 5) and np.isfinite(audits).all(), "invalid observations")
    paths = dict(zip(LEVELS, x.transpose(1, 0, 2), strict=True))
    gains = np.stack([paths[k]-paths["intact"] for k in REFERENCES], axis=-1)
    result = paired(gains.reshape(20, 512, 3).mean(1))
    for j, k in enumerate(REFERENCES):
        result["contrasts"][k]["contributions"] = parts(gains[:, :, j], flags[:, 0])
    views = {}
    for j, k in enumerate(VIEWS):
        counts = {name: sum(item[j][name] for item in work) for name in COUNTS}
        require(counts["exact_supported"]+counts["short_supported"] == int(flags[:, j].sum()),
                "support drift")
        views[k] = dict(counts=counts, audit=dict(zip(AUDITS, audits[:, j].max(0).tolist(), strict=True)),
                        contributions=parts(paths["native"]-paths[k], flags[:, j]))
    return dict(levels={k: level(v) for k, v in paths.items()}, views=views, **result)
