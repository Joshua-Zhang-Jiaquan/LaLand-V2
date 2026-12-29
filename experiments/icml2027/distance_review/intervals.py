"""Crossed seed and document draws shared across estimands and both cost bases."""

import math

import numpy as np
from data import check
from .design import BUDGETS, LANGUAGES, DEPTHS, DOCS, ROLES

DRAWS = 10000
SEED = 69033217
ALPHA = 0.05
METRICS = (*ROLES, "paired_gain")
FAMILY = ("candidate", "paired_gain")
CELLS = len(BUDGETS) * len(LANGUAGES) * len(DEPTHS) * len(FAMILY)


def _weights(rng, n, draws):
    choice = rng.integers(n, size=(draws, n))
    counts = np.zeros((draws, n), dtype=np.int16)
    np.add.at(counts, (np.arange(draws)[:, None], choice), 1)
    return counts


def _crossed(x, *, draws=DRAWS, seed=SEED):
    """Return [draw, basis, arm, language, depth]. All source rows must be aligned."""
    rng = np.random.default_rng(seed)
    b, a, seeds, l, d, n = x.shape
    sw = _weights(rng, seeds, draws)
    samples = np.empty((draws, b, a, l, d))
    for language in range(l):
        for group in range(d):
            dw = _weights(rng, n, draws)
            samples[:, :, :, language, group] = np.einsum(
                "rs,ri,basi->rba", sw, dw, x[:, :, :, language, group], dtype=np.int64
            ) / (n * seeds)
    return samples


def _metrics(x, axis):
    candidate, control = np.split(x, 2, axis=axis)
    return np.concatenate((candidate, control, candidate - control), axis=axis)


def _intervals(estimated, replicates):
    """A single one-sided max-deviation bootstrap band for the fixed forty cells."""
    chosen = [METRICS.index(m) for m in FAMILY]
    errors = replicates[:, :, chosen] - estimated[None, :, chosen]
    check(
        errors.shape[1:] == (len(BUDGETS), len(FAMILY), len(LANGUAGES), len(DEPTHS)),
        "incomplete simultaneous family",
    )
    maxima = errors.reshape(len(errors), CELLS).max(1)
    radius = max(0.0, float(np.quantile(maxima, 1 - ALPHA, method="higher")))
    return radius, np.quantile(replicates, [ALPHA / 2, 1 - ALPHA / 2], axis=0)


def summarize(net):
    """Estimate direct net recovery and paired superiority independently by depth."""
    check(
        net.ndim == 6
        and net.shape[:2] == (len(BUDGETS), 2)
        and net.shape[2] in (1, 3)
        and net.shape[3:] == (len(LANGUAGES), len(DEPTHS), DOCS)
        and net.dtype.kind == "i"
        and np.all(np.isin(net, (-1, 0, 1))),
        "unregistered outcome grid",
    )
    by_seed = _metrics(net.mean(-1), 1)
    estimate = by_seed.mean(2)
    samples = _metrics(_crossed(net), 2)
    radius, ci = _intervals(estimate, samples)
    details = {}
    for b, basis in enumerate(BUDGETS):
        details[basis] = {}
        for l, language in enumerate(LANGUAGES):
            rows = []
            for g, d in enumerate(DEPTHS):
                unit = {}
                for k, label in enumerate(METRICS):
                    idx = (b, k, l, g)
                    point = float(estimate[idx])
                    dist = samples[(slice(None), *idx)]
                    row = dict(
                        estimate=point,
                        ci95=ci[(slice(None), *idx)].tolist(),
                        by_seed=by_seed[b, k, :, l, g].tolist(),
                        constant_draws=bool(np.ptp(dist) == 0),
                    )
                    if label in FAMILY:
                        # Each independent document contributes its seed mean, in [-m,m].
                        m = 2 if label == "paired_gain" else 1
                        penalty = 2 * m * math.sqrt(math.log(CELLS / ALPHA) / (2 * DOCS))
                        row.update(
                            simultaneous_bootstrap_lower=max(-m, point - radius),
                            conditional_document_lower=max(-m, point - penalty),
                        )
                    unit[label] = row
                rows.append(dict(depth=d, documents=DOCS, **unit))
            weakest = {}
            for k in FAMILY:
                weakest[k] = {
                    key: min(r[k][key] for r in rows)
                    for key in (
                        "estimate",
                        "simultaneous_bootstrap_lower",
                        "conditional_document_lower",
                    )
                }
            details[basis][language] = dict(by_original_depth=rows, minimum_over_depths=weakest)
    return (
        dict(
            draws=DRAWS,
            bootstrap_seed=SEED,
            alpha=ALPHA,
            simultaneous_cells=CELLS,
            max_deviation=radius,
        ),
        details,
    )
