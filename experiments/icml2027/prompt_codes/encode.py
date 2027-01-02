"""Fixed 64-bit prompt codes from strictly preceding token IDs."""

import numpy as np

_VOCAB = 248070
_SLOTS = 4096
_BITS = 64
_CHUNK = 4096


def storage():
    """Return slot-map and three-bank table payload bytes, excluding scratch and output."""
    return 2 * _VOCAB + 2 * 3 * _SLOTS * _BITS


def _check(words, slots, table, stages):
    if type(stages) is not int or stages not in (1, 3):
        raise ValueError("stages must be 1 or 3")
    if (type(words) is not np.ndarray or words.dtype != np.uint32 or words.ndim != 1
            or not 1 <= words.size <= 524288 or words.max() >= _VOCAB):
        raise ValueError("expected 1..524288 uint32 word IDs below 248070")
    if (type(slots) is not np.ndarray or slots.dtype != np.uint16
            or slots.shape != (_VOCAB,) or slots.max() >= _SLOTS):
        raise ValueError("expected a uint16 vocabulary map into 4096 slots")
    if (type(table) is not np.ndarray or table.dtype != np.int16
            or table.shape != (3, _SLOTS, _BITS)
            or table.min() < -16384 or table.max() > 16384):
        raise ValueError("expected int16[3,4096,64] entries in [-16384,16384]")


def _block(history, table, size, stages):
    # The last size slots align exactly to lag 1. At most 15 extra slots
    # carry older history into the block. Weighting happens after widening.
    values = table[0, history[-size:]].astype(np.int32)
    values *= 12
    if stages == 3:
        # For block start s, prefix[k] sums positions strictly before
        # s - 16 + k, starting at s - 16. Negative positions stay zero.
        # Each prefix has at most 4111 terms of magnitude <= 16384.
        prefix = np.zeros((size + 16, _BITS), dtype=np.int32)
        delta = np.empty_like(values)
        for bank, near, far, weight in ((1, 2, 4, 4), (2, 5, 16, 1)):
            np.cumsum(table[bank, history], axis=0, dtype=np.int32,
                      out=prefix[-len(history):])
            lo, hi = 16 - far, 17 - near
            np.subtract(prefix[hi:hi + size], prefix[lo:lo + size], out=delta)
            delta *= weight
            values += delta
    packed = np.packbits(values >= 0, axis=1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u8").reshape(-1)


def encode(words, slots, table, *, stages=3):
    """Return little-endian uint64 codes, with code t available before word t.

    Weight lag 1 by 12. Three stages also weight lags 2..4 by 4 and
    lags 5..16 by 1 using separate banks. Component j sets bit j on a
    nonnegative sum. Empty history therefore sets all 64 bits.
    """
    _check(words, slots, table, stages)
    out = np.empty(words.size, dtype="<u8")
    out[0] = (1 << _BITS) - 1
    lookback = 16 if stages == 3 else 1
    for start in range(1, words.size, _CHUNK):
        stop = min(words.size, start + _CHUNK)
        history = slots[words[max(0, start - lookback):stop - 1]]
        out[start:stop] = _block(history, table, stop - start, stages)
    return out
