"""Training-only scalar quantizers and packed asymmetric scores for 640-D keys."""

from dataclasses import dataclass

import numpy as np

__all__ = ("WIDTH", "BYTES", "Book", "Block", "fit", "projected", "encode", "scores", "exact")
WIDTH = 640
# Each contiguous group is (bits per coordinate, number of coordinates).
_LAYOUT = {
    "M": ((4, 160), (2, 320)),
    "D4": ((4, 320),),
    "D2": ((2, 640),),
    "Raw": ((2, 640),),
    "H": ((4, 80), (2, 160)),
}
BYTES = {k: sum(b * d for b, d in layout) // 8 for k, layout in _LAYOUT.items()}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _matrix(a, columns):
    _require(type(a) is np.ndarray and a.dtype == np.float32 and a.ndim == 2
             and len(a) > 0 and a.shape[1] == columns and np.isfinite(a).all(),
             "expected a nonempty finite FP32 matrix of the prescribed width")


def _freeze(a, shape):
    _require(type(a) is np.ndarray and a.dtype == np.float32 and a.shape == shape
             and np.isfinite(a).all(), "invalid FP32 codebook array")
    # An immutable backing store also prevents re-enabling the writeable flag.
    return np.frombuffer(a.tobytes(order="C"), dtype=np.float32).reshape(shape)


@dataclass(frozen=True, slots=True, eq=False)
class Block:
    """One byte-aligned run of independent scalar quantizers of a common bit depth."""

    bits: int
    edges: np.ndarray
    levels: np.ndarray

    def __post_init__(self):
        _require(type(self.bits) is int and self.bits in (2, 4), "expected 2 or 4 bits")
        _require(type(self.edges) is np.ndarray and self.edges.ndim == 2,
                 "invalid boundary matrix")
        d, k = len(self.edges), 1 << self.bits
        _require(0 < d <= WIDTH and d * self.bits % 8 == 0, "invalid block width")
        for name, cols in (("edges", k - 1), ("levels", k)):
            x = _freeze(getattr(self, name), (d, cols))
            _require(np.all(x[:, 1:] >= x[:, :-1]), "unordered scalar quantizer")
            object.__setattr__(self, name, x)


@dataclass(frozen=True, slots=True, eq=False)
class Book:
    """Frozen mean, column directions and consecutive blocks in packing order."""

    name: str
    mean: np.ndarray
    axes: np.ndarray
    blocks: tuple[Block, ...]

    def __post_init__(self):
        _require(type(self.name) is str and self.name in _LAYOUT, "unknown format")
        _require(type(self.blocks) is tuple and all(type(b) is Block for b in self.blocks)
                 and tuple((b.bits, len(b.edges)) for b in self.blocks) == _LAYOUT[self.name],
                 "blocks do not match the prescribed format")
        d = sum(len(b.edges) for b in self.blocks)
        object.__setattr__(self, "mean", _freeze(self.mean, (WIDTH,)))
        object.__setattr__(self, "axes", _freeze(self.axes, (WIDTH, d)))
        if self.name == "Raw":
            _require(np.array_equal(self.axes, np.eye(WIDTH, dtype=np.float32)),
                     "Raw requires the centered identity basis")
        else:
            v = self.axes.astype(np.float64)
            _require(np.allclose(v.T @ v, np.eye(d), rtol=0., atol=4.e-6),
                     "nonorthogonal axes")


def _project(x, mean, axes):
    """Use the stored FP32 basis in FP64, rounding once before the scalar lookup."""
    d = WIDTH if axes is None else axes.shape[1]
    v = None if axes is None else axes.astype(np.float64)
    z = np.empty((len(x), d), np.float32)
    for i in range(0, len(x), 2048):
        sl = slice(i, i + 2048)
        centered = x[sl].astype(np.float64)
        centered -= mean
        z[sl] = centered if v is None else centered @ v
    _matrix(z, d)
    return z


def projected(book, x):
    """Return unquantized centered FP32 coordinates in the book's column order."""
    _require(type(book) is Book, "expected Book")
    _matrix(x, WIDTH)
    return _project(x, book.mean, None if book.name == "Raw" else book.axes)


def _lloyd(z, bits):
    """Fit each FP32 column in FP64, with K=2**bits and sorted samples u.

    Initialize level j at u[floor((j+1/2)*n/K)], indexing from zero. Repeat
    16 times. Form adjacent midpoint cuts, assign ties to the lower code
    and replace each occupied level by its mean in sorted sample order.
    Empty levels retain their previous values. Recompute midpoint cuts after
    update 16, then round cuts and levels separately to FP32 for storage.
    """
    n, d = z.shape
    k = 1 << bits
    centers = ((2 * np.arange(k) + 1) * n) // (2 * k)
    cuts = np.empty((d, k - 1), np.float32)
    levels = np.empty((d, k), np.float32)
    boundaries = np.empty(k + 1, dtype=np.intp)
    boundaries[0], boundaries[-1] = 0, n
    for j in range(d):
        u = z[:, j].astype(np.float64)
        u.sort()
        c = u[centers]
        for _ in range(16):
            edges = .5 * (c[1:] + c[:-1])
            # Count samples <= each cut. This is left insertion of each
            # sample into edges, even when cuts coincide.
            boundaries[1:-1] = np.searchsorted(u, edges, side="right")
            sizes = np.diff(boundaries)
            active = sizes > 0
            starts = boundaries[:-1][active]
            c[active] = np.add.reduceat(u, starts) / sizes[active]
        cuts[j] = .5 * (c[1:] + c[:-1])
        levels[j] = c
    return Block(bits, cuts, levels)


def fit(x):
    """Fit all books to one prefix sample, without labels or reader feedback.

    Use the FP64 population covariance and descending eigh columns. The first
    maximum-absolute entry in each column has positive sign. Require only the
    historical top-320 rank check. Fit on coordinates obtained using the FP32
    stored mean and axes, sharing quantizers for identical directions and rates.
    """
    _matrix(x, WIDTH)
    _require(len(x) >= 768 and len(x) % 256 == 0, "need complete quantile groups")
    centered = x.astype(np.float64)
    mean = centered.mean(0)
    centered -= mean
    w, v = np.linalg.eigh(centered.T @ centered / len(x))
    del centered
    _require(np.isfinite(w).all() and w[-320] > w[-1] * 1.e-12, "degenerate projection")
    v = v[:, ::-1]
    v *= np.sign(v[np.abs(v).argmax(0), np.arange(WIDTH)])
    axes, mean = v.astype(np.float32, order="C"), mean.astype(np.float32)
    del v
    z = _project(x, mean, axes)
    banks = {4: _lloyd(z[:, :320], 4), 2: _lloyd(z, 2)}
    del z
    raw = _lloyd(_project(x, mean, None), 2)
    books = {}
    for name, layout in _LAYOUT.items():
        if name == "Raw":
            books[name] = Book(name, mean, np.eye(WIDTH, dtype=np.float32), (raw,))
            continue
        blocks, start = [], 0
        for bits, count in layout:
            bank = banks[bits]
            sl = slice(start, start + count)
            blocks.append(Block(bits, bank.edges[sl], bank.levels[sl]))
            start += count
        books[name] = Book(name, mean, axes[:, :start], tuple(blocks))
    return books


def encode(book, x):
    """One row per event. Coordinates fill each byte starting at bit zero."""
    z = projected(book, x)
    out = np.zeros((len(z), BYTES[book.name]), np.uint8)
    start = offset = 0
    for b in book.blocks:
        span = 8 // b.bits
        for j, edges in enumerate(b.edges):
            ids = np.searchsorted(edges, z[:, start + j], side="left").astype(np.uint8)
            out[:, offset + j // span] |= ids << (b.bits * (j % span))
        start += len(b.edges)
        offset += len(b.edges) // span
    return out


def _query(book, q):
    _matrix(q, WIDTH)
    x = q.astype(np.float64)
    return (x if book.name == "Raw" else x @ book.axes), (x @ book.mean)[:, None]


def _finish(dot):
    dot /= WIDTH
    out = dot.astype(np.float32)
    _matrix(out, dot.shape[1])
    return out


def exact(book, z, q):
    """Unquantized control for supplied projected FP32 keys, including M's 480 axes."""
    _require(type(book) is Book, "expected Book")
    _matrix(z, book.axes.shape[1])
    directions, offset = _query(book, q)
    out = np.empty((len(q), len(z)), np.float32)
    keys = z.astype(np.float64).T
    for i in range(0, len(q), 32):
        sl = slice(i, i + 32)
        out[sl] = _finish(offset[sl] + directions[sl] @ keys)
    return out


def _tables(book):
    # All possible byte reconstructions. This is independent of the number
    # and contents of the stored events.
    start = offset = 0
    for b in book.blocks:
        span = 8 // b.bits
        count = len(b.edges) // span
        ids = np.arange(256)[:, None] >> (b.bits * np.arange(span))
        ids &= (1 << b.bits) - 1
        rows = np.arange(len(b.edges)).reshape(count, 1, span)
        lookup = b.levels[rows, ids].astype(np.float64).transpose(0, 2, 1)
        yield slice(start, start + len(b.edges)), offset, lookup
        start += len(b.edges)
        offset += count


def scores(book, codes, q):
    """Return FP32 q·reconstruction/640 via one table per byte for up to 32 queries.

    Project only the queries. Accumulate the mean offset and byte contributions
    in FP64 in packing order. No historical key vector is decoded at lookup.
    """
    _require(type(book) is Book and type(codes) is np.ndarray and codes.dtype == np.uint8
             and codes.ndim == 2 and len(codes) > 0 and codes.shape[1] == BYTES[book.name],
             "invalid packed archive")
    directions, offset = _query(book, q)
    bases = tuple(_tables(book))
    out = np.empty((len(q), len(codes)), np.float32)
    for i in range(0, len(q), 32):
        sl = slice(i, i + 32)
        sums = np.broadcast_to(offset[sl], out[sl].shape).copy()
        scratch = np.empty_like(sums)
        for cols, first, lookup in bases:
            parts = directions[sl, cols].reshape(len(sums), len(lookup), -1).transpose(1, 0, 2)
            tables = parts @ lookup
            for j, table in enumerate(tables):
                np.take(table, codes[:, first + j], axis=1, mode="clip", out=scratch)
                sums += scratch
        out[sl] = _finish(sums)
    return out
