"""Fit lexical offsets by parity. Stream the smaller corrections in history order."""
from dataclasses import dataclass

import numpy as np

from confirmation_training.binding import bind
from sketch_law import Batch
from sketch_trial import training
from sketch_trial.projection import require

from . import ARMS, FOLDS, opposite, scoring


def fit_fold(rows, name):
    """Use the exact earlier lexical fitting code on one half of its own training inputs."""
    require(name in FOLDS, "unknown lexical fold")
    run = bind(training.optimize, FITS=FOLDS, combine=bind(training.combine, FITS=FOLDS))
    # optimize returns a new vector and an information record.
    return run(rows, name, maxiter=500)


@dataclass(frozen=True)
class Example:
    index: int
    lexical: str
    batch: Batch
    offset: np.ndarray
    z: np.ndarray
    labels: np.ndarray
    target: np.ndarray
    arm: str


def _check(example, name, index):
    e = example
    require(type(e) is Example and e.arm == name and type(e.index) is int
            and e.index == index and e.lexical == opposite(index)
            and index not in FOLDS[e.lexical], "wrong row, fit or parity")
    require(type(e.batch) is Batch and e.batch.n == 256, "invalid batch")
    m = len(e.batch.words)
    widths = np.diff(e.batch.ptr)
    require(widths.min() >= 15 and widths.max() <= 47, "wrong candidate count")
    for a, form in ((e.offset, (m,)), (e.z, (m, 6))):
        require(type(a) is np.ndarray and a.dtype == np.float64 and a.shape == form
                and np.isfinite(a).all(), "invalid feature array")
    e.batch._targets(e.labels, e.target)


def combine(rows, name):
    """Concatenate raw scores, never recompute them after changing GEMV blocks."""
    require(name in ARMS, "unknown correction")
    n = 192 * 256
    m = 47 * n
    offset = np.empty(m)
    z = np.empty((m, 6))
    ptr = np.zeros(n + 1, np.int32)
    ids = np.empty(m, np.int32)
    lp = np.empty(m)
    y, target = np.empty(n, np.int32), np.empty(n)
    items = 0
    for i, e in zip(range(192), rows, strict=True):
        _check(e, name, i)
        end = items + len(e.batch.words)
        section = slice(items, end)
        ptr[i*256 + 1:(i+1)*256 + 1] = e.batch.ptr[1:] + items
        ids[section], lp[section] = e.batch.words, e.batch.logp
        offset[section], z[section] = e.offset, e.z
        y[i*256:(i+1)*256], target[i*256:(i+1)*256] = e.labels, e.target
        items = end
    # All linear offsets are already materialized. Only the ragged law is needed here.
    blank = np.zeros((items, 1), dtype=np.float32)
    return Batch(ptr, ids[:items], lp[:items], blank), offset[:items], z[:items], y, target


def fit(rows, name):
    batch, offset, z, y, target = combine(rows, name)
    args = (batch, offset, z, y, target)
    solution = scoring.fit(*args, l2=training.L2, maxiter=500)
    require(solution.success and solution.status == 0, "correction did not converge")
    final = solution.x.copy()
    value, grad = scoring.objective(*args, final, l2=training.L2)
    require(value == solution.fun and np.array_equal(grad, solution.jac)
            and np.isfinite(value) and np.isfinite(grad).all(), "inconsistent final objective")
    score = scoring.predict(batch, offset, z, final).observe(y, target)
    loss = float(score.nll.mean())
    require(abs(loss + .5 * training.L2 * (final @ final) - value) <= 1.e-12,
            "loss and penalty disagree")
    info = dict(arm=name, rows=192, positions=batch.n, candidates=len(batch.words),
                penalized=value, loss=loss, iterations=int(solution.nit),
                evaluations=int(solution.nfev), clipped=int(score.clipped.sum()),
                infinity_norm=float(np.abs(grad).max()), parameters=len(final))
    return final, info
