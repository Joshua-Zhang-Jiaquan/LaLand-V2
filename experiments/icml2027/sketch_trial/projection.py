"""Per-token code computed on the state immediately before accepting its token."""
from dataclasses import dataclass

import numpy as np

from sketch_index import VOCAB

SEED = 815011
WIDTH = 640
BITS = 64
RNG = np.random.Generator(np.random.PCG64(SEED))
SIGNS = (2 * RNG.integers(2, size=(WIDTH, BITS), dtype=np.int8) - 1).astype(np.float64)
SIGNS.setflags(write=False)
del RNG


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def raw(states):
    """Multiply by fixed signs. No per-sequence centering or input-length scaling."""
    require(isinstance(states, np.ndarray) and states.ndim == 2 and states.shape[1] == WIDTH
            and states.dtype in (np.float32, np.uint16), "wrong state geometry")
    out = np.empty((len(states), BITS), dtype=np.float64)
    for i in range(0, len(states), 1024):
        part = states[i:i + 1024]
        if states.dtype == np.uint16:
            part = (part.astype(np.uint32) << 16).view(np.float32)
        require(np.isfinite(part).all(), "invalid decoder state")
        # Give single-row inference the same operation and reduction order as a trace.
        out[i:i + len(part)] = np.einsum("ij,jk->ik", np.ascontiguousarray(part, np.float64),
                                        SIGNS, optimize=False)
    return out


def encode(v):
    require(isinstance(v, np.ndarray) and v.shape[-1] == BITS and np.isfinite(v).all(),
            "invalid code vector")
    packed = np.packbits(v >= 0, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u8").reshape(v.shape[:-1])


def signs(keys):
    keys = np.ascontiguousarray(keys)
    require(keys.dtype == np.uint64 and keys.ndim == 1, "invalid keys")
    bits = np.unpackbits(keys.astype("<u8", copy=False).view(np.uint8), bitorder="little")
    return 2. * bits.reshape(-1, BITS) - 1.


@dataclass(frozen=True)
class Transform:
    center: np.ndarray
    spread: np.ndarray
    frequency: np.ndarray

    def __post_init__(self):
        for x, n in ((self.center, BITS), (self.spread, BITS), (self.frequency, VOCAB)):
            require(isinstance(x, np.ndarray) and x.shape == (n,) and x.dtype == np.float64
                    and np.isfinite(x).all(), "invalid fitted transform")
        require((self.spread > 0).all() and (self.frequency >= 0).all(), "invalid scales")

    def apply(self, states, suffix=256):
        require(type(suffix) is int and 0 < suffix <= len(states), "invalid suffix")
        v = raw(states)
        v -= self.center
        v /= self.spread
        np.clip(v, -4., 4., out=v)
        return encode(v), v[-suffix:].copy()


def fit_transform(prompts, *, documents=192, length=16128):
    """Accumulate prompt moments in FP64. Never include the 256 supervised targets."""
    require(type(documents) is int and 1 <= documents <= 192 and type(length) is int
            and 0 < length <= 16128, "invalid fitting dimensions")
    total, squares = np.zeros(BITS), np.zeros(BITS)
    counts = np.zeros(VOCAB, np.int64)
    n = 0
    for words, states in prompts:
        require(n < documents and isinstance(words, np.ndarray) and len(states) == length
                and words.shape == (length,) and words.dtype.kind in "iu"
                and words.min() >= 0 and words.max() < VOCAB, "wrong prompt")
        r = raw(states)
        total += r.sum(0)
        squares += np.square(r).sum(0)
        counts += np.bincount(words.astype(np.int64), minlength=VOCAB)
        n += 1
    require(n == documents and counts.sum() == n * length, "wrong document count")
    mean = total / (n * length)
    variance = squares / (n * length) - mean**2
    require((variance > 0).all(), "constant projection")
    return Transform(mean, np.sqrt(variance), np.log1p(counts) / np.log1p(n * length))


def feedback(real, ptr, representatives, codes, weights):
    """Original query plus probability-weighted signs of the supported representatives."""
    require(real.dtype == np.float64 and real.shape == (len(ptr) - 1, BITS)
            and ptr.dtype == np.int32 and ptr[0] == 0 and (np.diff(ptr) > 0).all()
            and ptr[-1] == len(weights) and representatives.shape == weights.shape
            and representatives.dtype == np.int32 and weights.dtype == np.float64
            and len(codes) >= len(real) and np.isfinite(weights).all()
            and np.all(weights >= 0) and (np.add.reduceat(weights, ptr[:-1]) <= 1. + 1e-12).all(),
            "invalid first prediction")
    require(len(real) > 0 and codes.dtype == np.uint64 and codes.ndim == 1
            and np.array_equal(encode(real), codes[-len(real):]),
            "feedback query does not encode to the original suffix")
    slots = np.repeat(np.arange(len(real)), np.diff(ptr))
    require(((representatives >= -1) &
             (representatives < len(codes) - len(real) + slots)).all(), "future evidence")
    keep = representatives >= 0
    chosen = representatives[keep]
    update = np.zeros_like(real)
    if len(chosen):
        contribution = weights[keep, None] * signs(codes[chosen])
        active = slots[keep]
        starts = np.r_[0, np.flatnonzero(active[1:] != active[:-1]) + 1]
        update[active[starts]] = np.add.reduceat(contribution, starts, axis=0)
    return encode(real + .75 * update)
