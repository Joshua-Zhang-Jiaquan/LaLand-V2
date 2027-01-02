"""Within-domain pair resampling and the locked two-panel error allocation."""
from math import fsum

import numpy as np

from short_report_262 import require

from . import ARMS, DIFFS, DRAWS, GATES, LEVELS, SCOPES, SEED, VIEWS, decisions


def _level(x, names):
    return dict(mean=float(x.mean()), by_domain=dict(zip(names, x.reshape(
        len(names), -1).mean(1).tolist(), strict=True)))


def _draws(matrix, n):
    # Stratum order is fixed. Reproduce each effect once by counting draws
    # and once by direct indexing in small independent chunks.
    rng = np.random.Generator(np.random.PCG64(SEED))
    strata = matrix.reshape(-1, n, len(DIFFS))
    boot = np.zeros((DRAWS, len(DIFFS)))
    check = np.zeros_like(boot)
    for block in strata:
        indices = rng.integers(n, size=(DRAWS, n))
        freq = np.bincount((indices + np.arange(DRAWS)[:, None] * n).ravel(),
                           minlength=DRAWS * n).reshape(DRAWS, n)
        require(np.all(freq.sum(1) == n), "missing bootstrap pair")
        boot += freq @ block / n
        for lo in range(0, DRAWS, 128):
            sl = slice(lo, lo + 128)
            check[sl] += block[indices[sl]].mean(1)
    error = float(np.max(np.abs(boot - check))) / len(strata)
    require(error < 1e-12, "bootstrap reductions disagree")
    return boot / len(strata), error


def contrasts(panel, matrix):
    _, _, n, groups = SCOPES[panel]
    require(matrix.shape == (len(groups) * n * 2, 10) and matrix.dtype == np.float64
            and np.isfinite(matrix).all(), "incomplete paired matrix")
    pairs = matrix.reshape(-1, 2, 10).mean(1)
    samples, check = _draws(pairs, n)
    constant = (np.ptp(pairs.reshape(-1, n, 10), axis=1) == 0.).all(0)
    scale = samples.std(0, ddof=1)
    scale[constant | (scale <= 1.e-15)] = 0.
    standardized = np.divide(np.abs(samples - pairs.mean(0)), scale,
                             out=np.zeros_like(samples), where=scale > 0.)
    critical = float(np.quantile(standardized.max(1), .975))
    effects = {}
    for j, (name, _) in enumerate(DIFFS):
        x = pairs[:, j]
        good, bad = int(np.sum(x > 1e-12)), int(np.sum(x < -1e-12))
        trimmed = min(good, 3)
        mu = float(x.mean())
        rad = critical * float(scale[j])
        effects[name] = dict(_level(x, groups), better=good, worse=bad,
                             ties=len(x) - good - bad, scale=float(scale[j]),
                             band=[mu - rad, mu + rad],
                             pointwise=np.quantile(samples[:, j], [.025, .975]).tolist(),
                             removed=trimmed, trimmed=float(np.sort(x)[:len(x)-trimmed].mean()))
    return dict(critical=critical, resample_error=check, effects=effects,
                decisions=decisions(effects))


def work(records):
    result = {}
    for name in GATES:
        observed = [x["work"][name] for x in records]
        info = {k: sum(a[k] for a in observed) for k in ("active", "eligible", "votes")}
        n = info["eligible"]
        values = {k: fsum(a["totals"][k] for a in observed) / n if n else None for k in ARMS}
        result[name] = dict(info, mean_retain=values)
    evidence = [r["checks"] for r in records]
    maxima = {k: max(m[k] for m in evidence) for k in evidence[0]}
    return dict(gates=result, audit=maxima, max_atoms=max(x["width"] for x in records))


def summarize(panel, records):
    _, _, n, names = SCOPES[panel]
    require(len(records) == n * len(names) * 2, "incomplete trajectories")
    values = {k: np.array([r["scores"][k] for r in records]) for k in LEVELS}
    levels = {k: _level(v, names) for k, v in values.items()}
    views = {name: work([r["proof"][j] for r in records]) for j, name in enumerate(VIEWS)}
    matrix = np.stack([values[k] - values[b] for k, b in DIFFS], axis=1)
    harms = {}
    for prefix in ("", "exchange_"):
        for k in ("keep", "return"):
            x = values[prefix + "safe"] - values[prefix + k]
            harms[prefix + k] = dict(worst=float(np.max(x, initial=0.)),
                                     mean_positive=float(np.maximum(x, 0.).mean()),
                                     worse=int((x > 1.e-12).sum()))
    return dict(levels=levels, views=views, harm=harms, **contrasts(panel, matrix))
