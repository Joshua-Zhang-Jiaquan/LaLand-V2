"""Compact prediction-key archives for a closed prefix of 128-event pages."""

from typing import NamedTuple

import numpy as np

__all__ = ["Packed", "pack", "payload_bytes", "unpack", "validate"]

_PAGE = 128
_GROUP = 32
_WIDTH = 640
_MODES = ("time", "cluster", "global", "zero")
_TIME = np.repeat(np.arange(4, dtype=np.uint8), _GROUP)
_SHIFTS = np.array([0, 2, 4, 6], dtype=np.uint8)


class Packed(NamedTuple):
    """BF16 words [K,640], packed local selectors [T/4] or [0], confidence bytes [T]."""

    centers: np.ndarray
    selectors: np.ndarray
    confidence: np.ndarray


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _count(t, mode):
    _require(type(mode) is str and mode in _MODES, "unknown packing mode")
    _require(type(t) is int and t > 0 and t % _PAGE == 0, "expected complete nonempty pages")
    k = t // _GROUP if mode in ("time", "cluster") else 1
    _require(k <= 2**31, "center index exceeds int32")
    return k


def payload_bytes(t, mode):
    """Exact total of the three array payloads, excluding Python and allocator overhead."""
    k = _count(t, mode)
    return 2 * _WIDTH * k + (t // 4 if k > 1 else 0) + t


def _bf16(mean):
    # Round once to FP32, then round discarded low bits to nearest, ties to even.
    bits = mean.astype(np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _mean(rows):
    # Explicit chronological left fold, including across page boundaries in global mode.
    # Iterating over rows avoids constructing a second T x 640 FP64 buffer.
    total = rows[0].astype(np.float64)
    for row in rows[1:]:
        np.add(total, row, out=total)
    return total / len(rows)


def _row_sums(terms):
    # Consume a temporary of separately formed FP64 products in feature order.
    # No BLAS, fused multiply-add or pairwise reduction.
    np.add.accumulate(terms, axis=1, out=terms)
    return terms[:, -1]


def _halves(rows, direction):
    projection = _row_sums(rows * direction)
    order = np.argsort(projection, kind="stable")
    high = np.zeros(len(rows), dtype=bool)
    high[order[len(rows) // 2 :]] = True
    return high


def _split(rows):
    """Return high membership after one reallocation. Rows are chronological."""
    delta = rows - _mean(rows)
    direction = delta[np.argmax(_row_sums(delta * delta))]
    high = _halves(rows, direction)
    # Boolean indexing preserves chronological order within each child.
    return _halves(rows, _mean(rows[high]) - _mean(rows[~high]))


def _cluster(rows):
    high = _split(rows)
    ids = np.empty(_PAGE, dtype=np.uint8)
    ids[~high] = _split(rows[~high])
    ids[high] = 2 + _split(rows[high])
    return ids


def pack(hidden, surprise, mode):
    """Pack only already closed pages. Membership uses hidden vectors alone."""
    _require(
        isinstance(hidden, np.ndarray)
        and hidden.dtype == np.float32
        and hidden.ndim == 2
        and hidden.shape[1] == _WIDTH,
        "expected float32 hidden [T,640]",
    )
    t = len(hidden)
    k = _count(t, mode)
    _require(
        isinstance(surprise, np.ndarray)
        and surprise.dtype == np.float32
        and surprise.shape == (t,)
        and np.all((surprise >= 0) & (surprise <= 16)),
        "expected float32 surprise [T] in [0,16]",
    )
    # Validate a page at a time, also for controls which ignore the vectors.
    for at in range(0, t, _PAGE):
        _require(np.isfinite(hidden[at : at + _PAGE]).all(), "expected finite hidden vectors")

    confidence = np.rint(surprise.astype(np.float64) * (255.0 / 16.0)).astype(np.uint8)
    centers = np.zeros((k, _WIDTH), dtype=np.uint16)
    selectors = np.empty(t // 4 if k > 1 else 0, dtype=np.uint8)
    if mode == "global":
        centers[0] = _bf16(_mean(hidden))
    elif k > 1:
        for at in range(0, t, _PAGE):
            page = hidden[at : at + _PAGE].astype(np.float64, order="C")
            ids = _TIME if mode == "time" else _cluster(page)
            for i in range(4):
                centers[at // _GROUP + i] = _bf16(_mean(page[ids == i]))
            words = ids.reshape(-1, 4) << _SHIFTS
            selectors[at // 4 : (at + _PAGE) // 4] = np.bitwise_or.reduce(words, axis=1)

    packed = Packed(centers, selectors, confidence)
    validate(packed, mode)
    return packed


def _checked(packed, mode):
    _require(isinstance(packed, Packed), "expected Packed")
    centers, selectors, confidence = packed
    _require(
        isinstance(confidence, np.ndarray)
        and confidence.dtype == np.uint8
        and confidence.ndim == 1,
        "expected confidence bytes [T]",
    )
    _require(
        isinstance(selectors, np.ndarray) and selectors.dtype == np.uint8 and selectors.ndim == 1,
        "expected a one-dimensional byte array of selectors",
    )
    t = len(confidence)
    if mode is None:
        mode = "cluster" if selectors.size else "global"
    k = _count(t, mode)
    _require(
        isinstance(centers, np.ndarray)
        and centers.dtype == np.uint16
        and centers.shape == (k, _WIDTH)
        and not np.any((centers & 0x7F80) == 0x7F80),
        "expected finite BF16 centers of the correct shape",
    )
    _require(selectors.size == (t // 4 if k > 1 else 0), "incorrect selector byte count")
    if k == 1:
        _require(mode != "zero" or not np.any(centers), "expected a zero center")
        return None

    local = ((selectors[:, None] >> _SHIFTS) & 3).reshape(-1, _PAGE)
    for i in range(4):
        _require(np.all(np.count_nonzero(local == i, axis=1) == _GROUP), "unbalanced page")
    if mode == "time":
        _require(np.all(local == _TIME), "incorrect chronological assignment")
    return local


def validate(packed, mode=None):
    """Raise ValueError on malformed payloads. An explicit mode adds its structural checks."""
    _checked(packed, mode)


def unpack(packed):
    """Return FP32 centers, absolute int32 center indices and FP32 decoded surprise."""
    local = _checked(packed, None)
    centers = (packed.centers.astype(np.uint32) << 16).view(np.float32)
    if local is None:
        ids = np.zeros(len(packed.confidence), dtype=np.int32)
    else:
        offset = np.arange(len(local), dtype=np.int32) * 4
        ids = (local.astype(np.int32) + offset[:, None]).ravel()
    surprise = (packed.confidence.astype(np.float64) * 16 / 255).astype(np.float32)
    return centers, ids, surprise
