"""Target-free transfer of the bounded contextual tilt to a sparse S batch."""

from dataclasses import dataclass

import numpy as np

from list_projection import project
from sketch_index import VOCAB
from sketch_law import Batch, _TOL

__all__ = ("Targets", "build")


@dataclass(frozen=True, slots=True)
class Targets:
    """Listed probabilities in batch order. The residual has zero log adjustment."""

    teacher: np.ndarray
    calibration: np.ndarray
    native: np.ndarray
    diagnostics: dict


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _vector(x):
    return type(x) is np.ndarray and x.ndim == 1 and x.dtype.kind in "iu"


def _native(b):
    """Use S's actual mass correction. Reject stale offsets or normalization."""
    _check(isinstance(b, Batch) and _vector(b.ptr) and _vector(b.words)
           and b.ptr.shape == (b.n + 1,) and b.n > 0 and b.ptr[0] == 0
           and b.ptr[-1] == len(b.words) and (b.ptr[1:] >= b.ptr[:-1]).all()
           and np.all((b.words >= 0) & (b.words < VOCAB))
           and b.logp.shape == b.words.shape and b.logp.dtype == np.float64
           and np.isfinite(b.logp).all() and (b.logp <= 0.).all(), "invalid list")
    row = np.repeat(np.arange(b.n), np.diff(b.ptr))
    raw = np.exp(b.logp)
    total = b._sum(raw)
    _check((total <= 1 + _TOL).all() and np.array_equal(b._row, row)
           and np.array_equal(b._scale, 1. / np.maximum(1., total))
           and np.array_equal(b._rest, np.maximum(0., 1. - total)), "stale batch mass")
    return raw * b._scale[row]


def _transfer(u, known, rest, multiplier):
    """Normalize once. Sum actual residual terms, even for nearly full lists."""
    old = u[known]
    z = rest + u[~known].sum() + old @ multiplier
    _check(np.isfinite(z) and z > 0., "invalid transfer normalizer")
    teacher = u / z
    teacher[known] = old * (multiplier / z)
    calibration = teacher.copy()
    mass = old.sum()
    if mass > 0.:
        # Normalize the weights first so a small K mass cannot erase its mean.
        mean = (old / mass) @ multiplier
        calibration[known] = old * (mean / z)
    return teacher, calibration, rest / z


@np.errstate(under="ignore")
def build(batch, dictionary, sizes, p, q, p_new, q_new):
    """Map list_projection.align.assemble outputs to the three frozen soft targets.

    dictionary holds first-occurrence token IDs, sizes counts the committed
    prefix before each prediction. Only committed IDs are inserted. Inspect
    padding for zero mass but never use it for lookup or summation. No labels,
    features or future ranks enter the mapping. The caller binds the original
    batch and forecasts to the same history.

    Diagnostics compare raw listed and dictionary log probabilities on K and
    the transferred probabilities on K against the original C projection.
    Mass checks include the unlisted residual, which the soft fit need not store.
    """
    native = _native(batch)
    n = batch.n
    _check(_vector(dictionary) and _vector(sizes) and sizes.shape == (n,)
           and np.all((sizes > 0) & (sizes <= len(dictionary)))
           and (sizes[1:] >= sizes[:-1]).all() and (sizes[1:] - sizes[:-1] <= 1).all(),
           "invalid prefix lengths")
    for a, shape in ((p, (n, len(dictionary))), (q, (n, len(dictionary))),
                     (p_new, (n,)), (q_new, (n,))):
        _check(type(a) is np.ndarray and a.shape == shape and a.dtype == np.float64,
               "invalid probability table")

    teacher = native.copy()
    calibration = native.copy()
    info = dict(rows=n, candidates=len(native), known_named=0, clipped=0,
                max_native_lp_error=0., max_C_change=0., max_mass_error=0.,
                max_K_error=0.)
    rank = {}
    for i, end in enumerate(sizes):
        stop = int(end)
        for j in range(len(rank), stop):
            token = int(dictionary[j])
            _check(0 <= token < VOCAB and token not in rank, "invalid committed ID")
            rank[token] = j
        s = slice(batch.ptr[i], batch.ptr[i+1])
        ids = batch.words[s].tolist()
        _check(len(set(ids)) == len(ids), "duplicate list entry")
        col = np.array([rank.get(word, -1) for word in ids], dtype=np.intp)
        known = col >= 0
        k = col[known]
        named = np.zeros((1, stop), np.bool_)
        named[0, k] = True
        for a in (p, q):
            _check((a[i, :stop] > 0.).all() and not a[i, stop:].any(),
                   "invalid committed mass or padding")

        # Keep temporary dense arrays bounded to a single committed prefix.
        f = project(p[i:i+1, :stop], q[i:i+1, :stop], p_new[i:i+1], q_new[i:i+1], named)
        u, rest = native[s], batch._rest[i]
        _check(u[~known].sum() <= p_new[i] + _TOL, "listed unseen mass exceeds its pool")
        residual = rest
        if k.size:
            lp = batch.logp[s][known]
            raw = p[i, k]
            error = np.abs(lp - np.log(raw))
            # At subnormal probabilities log(exp(lp)) may differ noticeably
            # even if the original FP64 or FP32 leader score agrees exactly.
            _check(np.all((error <= 1.e-5) | (raw == np.exp(lp))
                          | (raw == np.exp(lp.astype(np.float32).astype(np.float64)))),
                   "listed native log probability disagrees with dictionary")

            d = f.diagnostics
            offset = np.log(d["teacher_tail"][0]) - np.log(d["native_tail"][0])
            tilt = np.log(f.known["J"][0, k]) - np.log(f._p[0, k]) - offset
            multiplier = np.exp(np.clip(tilt, -12., 12.))
            teacher[s], calibration[s], residual = _transfer(u, known, rest, multiplier)
            change = np.abs(teacher[s][known] - f.known["C"][0, k])
            info["max_native_lp_error"] = max(info["max_native_lp_error"], float(error.max()))
            info["max_C_change"] = max(info["max_C_change"], float(change.max()))
            info["known_named"] += int(k.size)
            info["clipped"] += int(d["clipped_count"][0])

        for prob, tail in ((native[s], rest), (teacher[s], residual), (calibration[s], residual)):
            err = abs(prob.sum() + tail - 1.)
            _check((prob >= 0.).all() and err <= 1.e-12, "invalid output mass")
            info["max_mass_error"] = max(info["max_mass_error"], float(err))
        err = abs(teacher[s][known].sum() - calibration[s][known].sum())
        _check(err <= 1.e-12, "calibration changed repeated listed mass")
        info["max_K_error"] = max(info["max_K_error"], float(err))

    for a in (teacher, calibration, native):
        a.setflags(write=False)
    return Targets(teacher, calibration, native, info)
