"""Fit three quantized lag ranges from repeated, checked prompt streams."""

from hashlib import sha256

import numpy as np

__all__ = ("fit",)

_VOCAB, _SLOTS, _DIM = 248070, 4096, 64
_RANGES = ((1, 1), (2, 4), (5, 16))
_SCALE = 4096.
_MULTIPLIER = (1, 1, 3)
_END = object()


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _array(value, dtype, shape):
    _need(isinstance(value, np.ndarray) and not np.ma.isMaskedArray(value)
          and value.dtype == dtype and value.shape == shape, "invalid prompt array")
    return np.ascontiguousarray(value)


def _stream(factory, documents, length, pins=None):
    try:
        source = iter(factory())
    except TypeError as exc:
        raise ValueError("expected a factory of prompt pairs") from exc
    for i in range(documents):
        pair = next(source, _END)
        _need(isinstance(pair, (tuple, list)) and len(pair) == 2, "expected a prompt pair")
        words = _array(pair[0], np.uint32, (length,))
        teacher = _array(pair[1], np.float64, (length, _DIM))
        _need(words.max() < _VOCAB, "word outside vocabulary")
        _need(np.isfinite(teacher).all() and teacher.min() >= -4. and teacher.max() <= 4.,
              "expected finite clipped components")
        # Fixed shapes and types give an unambiguous boundary between the two
        # C-order buffers. Compare before using this document in a fit pass.
        h = sha256(words)
        h.update(teacher)
        digest = h.digest()
        if pins is not None:
            _need(digest == pins[i], "prompt replay changed")
        yield words, teacher, digest
    _need(next(source, _END) is _END, "extra prompt")


def _vocabulary(factory, documents, length):
    counts = np.zeros(_VOCAB, np.int64)
    pins = []
    for words, _, digest in _stream(factory, documents, length):
        np.add.at(counts, words, 1)
        pins.append(digest)
    # Observed IDs appear in ascending order before the stable frequency sort.
    used = np.flatnonzero(counts)
    top = used[np.argsort(-counts[used], kind="stable")[:_SLOTS-1]]
    slots = np.zeros(_VOCAB, np.uint16)
    slots[top] = np.arange(1, len(top)+1, dtype=np.uint16)
    return slots, pins


def _residual(teacher, codes, fitted, prefix, work, prediction):
    """Return the residual scaled by 1, 1, or 3 for the current fit stage."""
    if not len(fitted):
        return teacher
    scale = _MULTIPLIER[len(fitted)]
    prediction.fill(0.)
    for stage, table in enumerate(fitted):
        lo, hi = _RANGES[stage]
        n, width = len(codes) - lo, hi - lo + 1
        # Prefix sums of quantized integers are exact in FP64. At target t
        # take slots [max(0,t-hi), t-lo], dividing even short windows by width.
        np.cumsum(table[codes[:n]], axis=0, dtype=np.float64, out=prefix[1:n+1])
        work[:width] = prefix[1:width+1]
        np.subtract(prefix[width+1:n+1], prefix[1:n-width+1], out=work[width:n])
        work[:n] *= scale // width
        prediction[lo:] += work[:n]
    # Keep the width-three contribution integral until the final mean.
    # For stage three this is (3*code1 + sum(code2))/4096 in FP64.
    prediction /= _SCALE
    if scale != 1:
        teacher = np.multiply(teacher, scale, out=prefix[1:])
    np.subtract(teacher, prediction, out=prediction)
    return prediction


def _stage(factory, documents, length, pins, slots, table, stage):
    lo, hi = _RANGES[stage]
    n, full = length - lo, length - hi
    pairs = np.minimum(hi - lo + 1, np.arange(n, 0, -1, dtype=np.int64))
    count = np.zeros(_SLOTS, np.int64)
    total = np.zeros((_SLOTS, _DIM), np.float64)
    prefix = np.empty((length+1, _DIM), np.float64)
    prefix[0] = 0.
    work = np.empty((length-1, _DIM), np.float64)
    prediction = np.empty((length, _DIM), np.float64) if stage else None
    for words, teacher, _ in _stream(factory, documents, length, pins):
        codes = slots[words]
        residual = _residual(teacher, codes, table[:stage], prefix, work, prediction)
        # At source i accumulate all in-bounds targets i+lo through i+hi.
        # The last hi-lo sources have fewer targets. Never reuse a prompt tail.
        np.cumsum(residual, axis=0, dtype=np.float64, out=prefix[1:])
        np.subtract(prefix[hi+1:], prefix[lo:lo+full], out=work[:full])
        np.subtract(prefix[-1], prefix[lo+full:length], out=work[full:n])
        np.add.at(count, codes[:n], pairs)
        np.add.at(total, codes[:n], work[:n])
    total /= (_MULTIPLIER[stage] * (count + 8))[:, None]
    np.clip(total, -4., 4., out=total)
    np.rint(total * _SCALE, out=total)
    table[stage] = total


def fit(factory, *, documents=192, length=16128):
    """Return read-only uint16 slots and int16 range vectors at scale 4096.

    Call factory() once to rank IDs and once per stage. Each pass must
    supply the same ordered (uint32 words, FP64 teacher) prompt pairs.
    Rounding each width-three mean before the third fit can move exact
    half ties by a few ulps. Reduce three times the residual, then divide
    by 3*(count+8). General FP64 sums still depend on reduction order.
    """
    _need(callable(factory) and type(documents) is int and 1 <= documents <= 192
          and type(length) is int and 17 <= length <= 16128, "invalid fitting dimensions")
    slots, pins = _vocabulary(factory, documents, length)
    table = np.zeros((len(_RANGES), _SLOTS, _DIM), np.int16)
    for stage in range(len(_RANGES)):
        _stage(factory, documents, length, pins, slots, table, stage)
    slots.setflags(write=False)
    table.setflags(write=False)
    return slots, table
