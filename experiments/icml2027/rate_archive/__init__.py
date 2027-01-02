"""Read a frozen F2 event stream with an independently encoded key at each old position."""

from dataclasses import dataclass

import numpy as np

from archive_read import LOCAL, PRIOR, TARGETS, WIDTH, _features, _need, _surprise
import dot_code
from dot_code import semantic_crop

from . import codec

ARMS = ("M", "D4", "D2", "Raw", "Z", "T", "H")
BASE = {k: "M" if k in ("Z", "T") else k for k in ARMS}


def sample(state):
    """Reject masked or subclassed arrays before the common pre-emission sampler."""
    _need(type(state) is np.ndarray, "expected ordinary state tape")
    return dot_code.sample(state)


@dataclass(frozen=True, eq=False)
class Archive(dot_code.Archive):
    """Inherit only the confidence decoder and field layout of the old reader."""

    book: codec.Book

    def __post_init__(self):
        _need(type(self.name) is str and self.name in ARMS and isinstance(self.book, codec.Book)
              and self.book.name == BASE[self.name], "arm and stored basis disagree")
        if self.name == "Z":
            _need(type(self.values) is np.ndarray and self.values.dtype == np.float32
                  and self.values.shape == (PRIOR, 480) and np.isfinite(self.values).all(),
                  "bad exact projection")
        else:
            _need(type(self.values) is np.ndarray and self.values.dtype == np.uint8
                  and self.values.shape == (PRIOR, codec.BYTES[self.book.name]), "invalid key bytes")
        _need(type(self.confidence) is np.ndarray and self.confidence.dtype == np.uint8
              and self.confidence.shape == (PRIOR,), "invalid write bytes")
        for field in ("values", "confidence"):
            original = getattr(self, field)
            data = np.frombuffer(original.tobytes(), dtype=original.dtype).reshape(original.shape)
            object.__setattr__(self, field, data)

    def dot(self, current):
        score = codec.exact if self.name == "Z" else codec.scores
        return score(self.book, self.values, current)


def close(books, name, earlier, surprise):
    """Close before scoring. Rotate only complete keys in T, leaving surprise aligned."""
    _need(type(earlier) is np.ndarray and type(surprise) is np.ndarray, "masked write input")
    _features(earlier, PRIOR)
    _surprise(surprise, PRIOR)
    _need(type(name) is str and name in ARMS and BASE[name] in books, "unexpected arm")
    book = books[BASE[name]]
    _need(isinstance(book, codec.Book) and book.name == BASE[name], "wrong book")
    confidence = np.rint(surprise.astype(np.float64) * 255. / 16.).astype(np.uint8)
    encode = codec.projected if name == "Z" else codec.encode
    values = encode(book, earlier)
    if name == "T":
        values = np.roll(values, PRIOR // 2, axis=0)
    return Archive(name, book, values, confidence)


class Reader(dot_code.Reader):
    """Keep the parent's address, local opportunity and evidence paths untouched."""

    def __init__(self, t, parent, recent, store, matrices):
        _need(type(recent) is np.ndarray, "masked recent state")
        _need(isinstance(store, Archive), "expected a rate archive")
        super().__init__(t, parent, recent, store, matrices)
