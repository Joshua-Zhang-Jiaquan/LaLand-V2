"""Target-free list projections of a fixed teacher onto a native distribution.

J keeps the teacher mass of each listed ID and one aggregate complement.
split also distinguishes the unlisted known IDs from the unseen vocabulary.
C bounds the individual log tilts of J against the native complement. It is
a diagnostic transformation and does not refit the distribution after clipping.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

__all__ = ("PATHS", "Projection", "project", "observe")
PATHS = ("J", "split", "C")
_MASS = 1e-10
_NLL = 1e-5
_BOUND = 12.0


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _array(x, shape, dtype):
    _need(type(x) is np.ndarray and x.shape == shape and x.dtype == dtype, "wrong shape or dtype")


def _freeze(x):
    x.setflags(write=False)
    return x


def _seal(d):
    return MappingProxyType({k: _freeze(x) for k, x in d.items()})


@dataclass(frozen=True, slots=True)
class Projection:
    """Read-only probabilities and diagnostics. Each 'new' entry is a group total."""

    known: MappingProxyType
    new: MappingProxyType
    diagnostics: MappingProxyType
    _p: np.ndarray
    _p_new: np.ndarray
    _p_total: np.ndarray
    _listed: np.ndarray
    _log_z: np.ndarray

    def observe(self, ordinals, native_nll):
        return observe(self, ordinals, native_nll)


def _normalize(x, new):
    _array(new, (len(x),), np.float64)
    _need(
        np.isfinite(x).all() and (x >= 0).all() and np.isfinite(new).all() and (new > 0).all(),
        "invalid mass or empty unseen group",
    )
    with np.errstate(over="ignore"):
        total = x.sum(axis=1) + new
    _need(np.all(np.abs(total - 1.0) <= _MASS), "distribution outside normalization tolerance")
    return x / total[:, None], new / total, total


def _spread(p, q, other, native, teacher):
    # Divide only in the tail, where the ratio is at most one. This also avoids
    # overflow when a teacher-to-native scale is larger than the FP64 range.
    out = np.zeros_like(p)
    np.divide(p, native[:, None], where=other & (native[:, None] > 0), out=out)
    out *= teacher[:, None]
    np.copyto(out, q, where=~other)
    return out


def _bounded(p, q, listed, p_tail, q_tail):
    rows, cols = np.nonzero(listed)
    offset = np.log(q_tail) - np.log(p_tail)
    tilt = np.log(q[rows, cols]) - np.log(p[rows, cols]) - offset[rows]
    bounded = np.clip(tilt, -_BOUND, _BOUND)
    multiplier = np.exp(bounded)
    z = p_tail + np.bincount(rows, weights=p[rows, cols] * multiplier, minlength=len(p))
    z[~listed.any(axis=1)] = 1.0
    known = p / z[:, None]
    known[rows, cols] = p[rows, cols] * (multiplier / z[rows])
    maximum = np.zeros(len(p))
    np.maximum.at(maximum, rows, np.abs(tilt))
    clipped = np.bincount(rows[tilt != bounded], minlength=len(p))
    return known, z, maximum, clipped


def project(p, q, p_new, q_new, listed):
    """Build all three forecasts without target information.

    The known-ID matrices are FP64 with a shared positive prefix and exact zero
    padding per row. The Boolean mask selects a subset of that prefix. The
    positive unseen totals complete each distribution to within 1e-10. Tiny
    input drift is normalized before forming all reported tails. Underflow
    counts include positive cells rounded to zero across all three paths.
    """
    _need(type(p) is np.ndarray and p.ndim == 2 and len(p) > 0, "expected a batch of rows")
    _array(p, p.shape, np.float64)
    _array(q, p.shape, np.float64)
    _array(listed, p.shape, np.bool_)
    support = p > 0
    _need(
        np.array_equal(support, q > 0)
        and not np.any(~support[:, :-1] & support[:, 1:])
        and not np.any(listed & ~support),
        "misaligned known or listed support",
    )
    # Do not modify or retain a writable view of any caller-supplied input.
    listed = listed.copy()
    other = ~listed
    with np.errstate(under="ignore"):
        p, p_new, p_total = _normalize(p, p_new)
        q, q_new, q_total = _normalize(q, q_new)
        p_old = p.sum(axis=1, where=other)
        q_old = q.sum(axis=1, where=other)
        p_tail = p_old + p_new
        q_tail = q_old + q_new
        joint = _spread(p, q, other, p_tail, q_tail)
        joint_new = (p_new / p_tail) * q_tail
        split = _spread(p, q, other, p_old, q_old)
        bounded, z, maximum, clipped = _bounded(p, q, listed, p_tail, q_tail)
        # An empty explicit list leaves J and C at the normalized native law.
        empty = ~listed.any(axis=1)
        joint[empty] = p[empty]
        joint_new[empty] = p_new[empty]
        known = dict(J=joint, split=split, C=bounded)
        new = dict(J=joint_new, split=q_new, C=p_new / z)

    error = np.zeros(len(p))
    underflow = np.zeros(len(p), dtype=np.int64)
    for key in PATHS:
        x, y = known[key], new[key]
        _need(
            (x >= 0).all() and (y >= 0).all() and not np.any(x[~support]),
            "invalid projected support",
        )
        error = np.maximum(error, np.abs(x.sum(axis=1) + y - 1.0))
        underflow += (support & (x == 0.0)).sum(axis=1) + (y == 0.0)
    tail_error = np.maximum(
        np.abs(joint.sum(axis=1, where=other) + joint_new - q_tail),
        np.abs(split.sum(axis=1, where=other) - q_old),
    )
    _need((error <= _MASS).all() and (tail_error <= _MASS).all(), "projected mass mismatch")
    diagnostics = dict(
        input_mass_error=np.maximum(np.abs(p_total - 1.0), np.abs(q_total - 1.0)),
        mass_error=error,
        tail_error=tail_error,
        underflow_count=underflow,
        native_tail=p_tail,
        teacher_tail=q_tail,
        native_old_tail=p_old,
        teacher_old_tail=q_old,
        max_abs_tilt=maximum,
        max_abs_clipped_tilt=np.minimum(maximum, _BOUND),
        clipped_count=clipped,
    )
    return Projection(
        _seal(known),
        _seal(new),
        _seal(diagnostics),
        _freeze(p),
        _freeze(p_new),
        _freeze(p_total),
        _freeze(listed),
        _freeze(np.log(z)),
    )


def observe(f, ordinals, native_nll):
    """Return FP64 NLL vectors keyed by PATHS from an already fixed forecast.

    Ordinals index known IDs or are -1 for unseen. The supplied native NLL
    describes a full token under the input native law. For unseen targets its
    conditional probability within the unseen group is common to all paths.
    Evaluate log factors directly so underflow in a materialized probability
    never requires an artificial floor. Accept at most 1e-5 nats of supplied
    FP32 discrepancy and expose any resulting tiny negative NLLs unchanged.
    """
    _need(type(f) is Projection, "expected a fixed projection")
    n, width = f._p.shape
    _need(
        type(ordinals) is np.ndarray
        and ordinals.dtype in (np.int32, np.int64)
        and ordinals.shape == (n,)
        and np.all((ordinals >= -1) & (ordinals < width)),
        "invalid known-ID ordinal",
    )
    _array(native_nll, (n,), np.float64)
    _need(np.isfinite(native_nll).all() and (native_nll >= -_NLL).all(), "invalid native NLL")
    old = ordinals >= 0
    i = np.flatnonzero(old)
    j = ordinals[i]
    _need(np.all(f._p[i, j] > 0), "target in dictionary padding")
    log_p = np.log(f._p[i, j])
    _need(
        np.all(np.abs(native_nll[i] + log_p + np.log(f._p_total[i])) <= _NLL),
        "known target disagrees with the native law",
    )
    d = f.diagnostics
    joint_scale = np.log(d["teacher_tail"]) - np.log(d["native_tail"])
    joint_scale[~f._listed.any(axis=1)] = 0.0
    native = native_nll + np.log(f._p_total)
    unseen = ~old
    conditional = native[unseen] + np.log(f._p_new[unseen])
    _need(np.all(conditional >= -_NLL), "unseen target exceeds its group")
    # J and C each rescale all unlisted words by a common factor.
    native[i] = -log_p
    loss = dict(J=native - joint_scale, split=np.empty(n), C=native + f._log_z)
    loss["split"][unseen] = conditional - np.log(f.new["split"][unseen])
    selected = f._listed[i, j]
    tail = i[~selected]
    loss["split"][tail] = (
        native[tail] + np.log(d["native_old_tail"][tail]) - np.log(d["teacher_old_tail"][tail])
    )
    row = i[selected]
    log_q = np.log(f.known["J"][row, j[selected]])
    loss["J"][row] = loss["split"][row] = -log_q
    tilt = log_q + native[row] - joint_scale[row]
    loss["C"][row] -= np.clip(tilt, -_BOUND, _BOUND)
    for x in loss.values():
        _need(
            np.isfinite(x).all() and (x[i] >= -_MASS).all() and (x[unseen] >= -_NLL - _MASS).all(),
            "invalid projected NLL",
        )
    return loss
