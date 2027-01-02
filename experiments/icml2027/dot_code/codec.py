"""Training-only key compression and asymmetric inner products for the F2 event archive."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


WIDTH = 640
BYTES = 40
BITS = (1, 2, 4, 8)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _matrix(x, columns):
    _require(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.ndim == 2
             and len(x) > 0 and x.shape[1] == columns and np.isfinite(x).all(),
             "expected nonempty finite FP32 matrix")


@dataclass(frozen=True, eq=False)
class Book:
    """A fixed set of directions, scalar cut points and reconstruction values."""

    bits: int
    mean: np.ndarray
    axes: np.ndarray
    edges: np.ndarray
    levels: np.ndarray
    scale: float

    def __post_init__(self):
        _require(type(self.bits) is int and self.bits in BITS, "wrong bit count")
        d, levels = 320 // self.bits, 1 << self.bits
        for name, shape in (("mean", (WIDTH,)), ("axes", (WIDTH, d)),
                            ("edges", (d, levels - 1)), ("levels", (d, levels))):
            a = getattr(self, name)
            _require(isinstance(a, np.ndarray) and a.dtype == np.float32 and a.shape == shape
                     and np.isfinite(a).all(), f"bad {name}")
            a = a.copy(order="C")
            a.flags.writeable = False
            object.__setattr__(self, name, a)
        _require(np.all(self.edges[:, 1:] >= self.edges[:, :-1])
                 and np.all(self.levels[:, 1:] >= self.levels[:, :-1]),
                 "unordered scalar quantizer")
        _require(type(self.scale) is float and isfinite(self.scale) and self.scale > 0.,
                 "invalid scale")
        _require(np.allclose(self.axes.T @ self.axes, np.eye(d), atol=4.e-6, rtol=0.),
                 "nonorthogonal basis")


def _project(x, mean, axes):
    # Fit and encode with the identical stored basis. Round once before the bin lookup.
    z = ((x.astype(np.float64) - mean) @ axes.astype(np.float64)).astype(np.float32)
    _matrix(z, axes.shape[1])
    return z


def projected(book, x):
    _matrix(x, WIDTH)
    return _project(x, book.mean, book.axes)


def _quantize(z, count):
    """Fit columns separately. A value equal to a boundary goes in the lower bin."""
    n, d = z.shape
    stops = np.arange(1, count) * (n // count)
    edges = np.empty((d, count - 1), dtype=np.float32)
    levels = np.empty((d, count), dtype=np.float32)
    reconstructed = np.empty_like(z)
    for j in range(d):
        values = z[:, j].astype(np.float64)
        order = np.sort(values)
        edges[j] = (order[stops - 1] + order[stops]) * .5
        ids = np.searchsorted(edges[j], z[:, j], side="left")
        pop = np.bincount(ids, minlength=count)
        sums = np.bincount(ids, weights=values, minlength=count)
        # Equal cut points may leave a bin empty. Use its upper cut, repeating the
        # final cut for an empty top bin. Training reconstructions are unaffected.
        levels[j, :-1] = edges[j]
        levels[j, -1] = edges[j, -1]
        np.divide(sums, pop, out=levels[j], where=pop > 0)
        reconstructed[:, j] = levels[j, ids]
    v = z.var(axis=0, dtype=np.float64)
    w = reconstructed.var(axis=0, dtype=np.float64)
    _require(v @ w > 0., "no retained training variance")
    scale = float(np.sqrt((v @ v) / (v @ w)))
    return edges, levels, scale


def fit(x):
    """Fit all four rates on the same prefix-only FP32 sample. No reader or labels."""
    _matrix(x, WIDTH)
    _require(len(x) >= 768 and len(x) % 256 == 0, "need complete quantile groups")
    centered = x.astype(np.float64)
    mean = centered.mean(0)
    centered -= mean
    w, v = np.linalg.eigh(centered.T @ centered / len(x))
    _require(w[-320] > w[-1] * 1.e-12 and np.isfinite(w).all(), "degenerate projection")
    v = v[:, -1:-321:-1]
    v *= np.sign(v[np.abs(v).argmax(0), np.arange(v.shape[1])])
    basis = v.astype(np.float32, order="C")
    mean = mean.astype(np.float32)
    books = {}
    for bits in BITS:
        axes = basis[:, :320 // bits].copy()
        z = _project(x, mean, axes)
        books[bits] = Book(bits, mean, axes, *_quantize(z, 1 << bits))
    return books


def encode(book, x):
    """First coordinate in the low bits, with no padding at any bit rate."""
    z = projected(book, x)
    out = np.zeros((len(x), BYTES), np.uint8)
    block = 8 // book.bits
    for j, boundary in enumerate(book.edges):
        code = np.searchsorted(boundary, z[:, j], side="left").astype(np.uint8)
        out[:, j // block] |= code << ((j % block) * book.bits)
    return out


def _query(book, q):
    _matrix(q, WIDTH)
    # The original implementation divides each input by sqrt(640).
    # Here only the query bears the common factor, after projection.
    x = q.astype(np.float64)
    offset = (x @ book.mean)[:, None]
    directions = x @ book.axes
    return directions, offset


def _finish(dot):
    out = (dot / WIDTH).astype(np.float32)
    _matrix(out, dot.shape[1])
    return out


def exact(book, z, q):
    """Unquantized projection control. Store z explicitly and charge it separately."""
    _matrix(z, book.axes.shape[1])
    directions, offset = _query(book, q)
    return _finish(offset + directions @ z.astype(np.float64).T)


def _rows(book):
    """For each byte position and each byte value, return its decoded coordinates."""
    block = 8 // book.bits
    ids = np.arange(256)[:, None] >> (book.bits * np.arange(block))
    ids &= (1 << book.bits) - 1
    rows = np.arange(len(book.levels)).reshape(BYTES, 1, block)
    return book.levels[rows, ids]


def scores(book, codes, q, *, scale=False):
    """Read packed keys through 40 per-query tables. Never expand the old key matrix."""
    _require(isinstance(codes, np.ndarray) and codes.dtype == np.uint8 and codes.ndim == 2
             and len(codes) > 0 and codes.shape[1] == BYTES and type(scale) is bool,
             "invalid code array or scale")
    directions, offset = _query(book, q)
    if scale:
        directions *= book.scale
    parts = directions.reshape(len(q), BYTES, -1).transpose(1, 0, 2)
    basis = _rows(book).astype(np.float64).transpose(0, 2, 1)
    dot = np.empty((len(q), len(codes)), dtype=np.float32)
    for start in range(0, len(q), 32):
        sl = slice(start, start + 32)
        tables = parts[:, sl, :] @ basis
        sums = np.broadcast_to(offset[sl], dot[sl].shape).copy()
        scratch = np.empty_like(sums)
        for j in range(BYTES):
            # The index is already an unsigned byte. Avoid a checked-mode copy.
            np.take(tables[j], codes[:, j], axis=1, out=scratch, mode="clip")
            sums += scratch
        dot[sl] = _finish(sums)
    return dot
