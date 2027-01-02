"""Opt-in, guarded FP64 projection for the serial bounded reader."""

import numpy as np

from sketch_trial import projection as _ref

__all__ = ["Transform", "eligible", "raw"]
_BLOCK = 256
_MIN_ROWS = 8
_CARRY = (_ref.WIDTH - 1).bit_length()  # ceil(log2(640))


def _validate(states):
    _ref.require(isinstance(states, np.ndarray) and states.ndim == 2
                 and states.shape[1] == _ref.WIDTH
                 and states.dtype in (np.uint16, np.float32), "wrong state geometry")


def _eligible(x):
    # Under a common power-of-two scale every magnitude has at most
    # p + (max_exponent - min_exponent) bits. Summing 640 takes at most 10 more.
    bf16 = x.dtype == np.uint16
    frac = 7 if bf16 else 23
    bits = x if bf16 else x.view(np.uint32)
    mag = bits & ((1 << (frac + 8)) - 1)
    peak = mag.max(axis=1)
    _ref.require((peak < (255 << frac)).all(), "invalid decoder state")
    mag[mag == 0] = 255 << frac  # Exclude both signs of zero from the minimum.
    # A subnormal has the same least bit as a normal with exponent field 1.
    low = np.maximum(mag.min(axis=1) >> frac, 1)
    high = np.maximum(peak >> frac, 1)
    return (peak != 0) & (high <= low + (53 - (frac + 1) - _CARRY))


def eligible(states):
    """Arithmetic certificate per row. Small batches and zero results have extra fallbacks."""
    _validate(states)
    mask = np.empty(len(states), dtype=np.bool_)
    for i in range(0, len(states), _BLOCK):
        mask[i:i + _BLOCK] = _eligible(states[i:i + _BLOCK])
    return mask


def _dot(x):
    if x.dtype == np.uint16:
        words = x.astype(np.uint32, order="C")
        words <<= 16
        x = words.view(np.float32)
    return np.ascontiguousarray(x, dtype=np.float64) @ _ref.SIGNS


def _project(part):
    if len(part) < _MIN_ROWS:
        return _ref.raw(part)
    safe = _eligible(part)
    if np.count_nonzero(safe) < _MIN_ROWS:
        return _ref.raw(part)
    # Resolve the sign of cancellation zeros with the original reduction.
    if safe.all():
        values = _dot(part)
        fallback = (values == 0.).any(axis=1)
    else:
        values = np.empty((len(part), _ref.BITS), dtype=np.float64)
        product = _dot(part[safe])
        values[safe] = product
        fallback = ~safe
        fallback[safe] = (product == 0.).any(axis=1)
    if fallback.any():
        values[fallback] = _ref.raw(part[fallback])
    return values


def raw(states):
    """Return the uncentered FP64 projection with the registered shape and signs."""
    _validate(states)
    if len(states) <= _BLOCK:
        return _project(states)
    result = np.empty((len(states), _ref.BITS), dtype=np.float64)
    for i in range(0, len(states), _BLOCK):
        result[i:i + _BLOCK] = _project(states[i:i + _BLOCK])
    return result


class Transform(_ref.Transform):
    """Reuse the original fitted arrays. Select explicitly in place of the reference class."""

    def apply(self, states, suffix=256):
        _ref.require(type(suffix) is int and 0 < suffix <= len(states), "invalid suffix")
        if len(states) < _MIN_ROWS:
            return super().apply(states, suffix)
        _validate(states)
        start = len(states) - suffix
        codes = np.empty(len(states), dtype="<u8")
        real = np.empty((suffix, _ref.BITS), dtype=np.float64)
        for i in range(0, len(states), _BLOCK):
            v = _project(states[i:i + _BLOCK])
            v -= self.center
            v /= self.spread
            np.clip(v, -4., 4., out=v)
            codes[i:i + len(v)] = _ref.encode(v)
            cut = max(i, start)
            if cut < i + len(v):
                real[cut - start:i + len(v) - start] = v[cut - i:]
        return codes, real
