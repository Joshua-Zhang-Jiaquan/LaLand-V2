"""Store independent prior-event keys while reusing F2's contextual read head."""

from dataclasses import dataclass

import numpy as np

from archive_read import LOCAL, PRIOR, TARGETS, WIDTH, _features, _need, _surprise
from confirmation_training.binding import bind
import semantic_crop

from . import codec

ARMS = ("C2", "C1", "C4", "C8", "T", "Z", "A")
BASE = {name: int(name[1:]) if name.startswith("C") else 2 for name in ARMS}


def sample(state):
    """Exactly 128 earlier training-prompt rows. Never inspect the scored suffix."""
    _need(isinstance(state, np.ndarray) and state.shape == (PRIOR + LOCAL, WIDTH)
          and state.dtype in (np.uint16, np.float32), "unaligned state tape")
    selected = state[63:16128:126].copy()
    if selected.dtype == np.uint16:
        selected = semantic_crop._keys(selected, 128)
    _features(selected, 128)
    return selected


@dataclass(frozen=True, eq=False)
class Archive:
    name: str
    book: codec.Book
    values: np.ndarray
    confidence: np.ndarray

    def __post_init__(self):
        _need(type(self.name) is str and self.name in ARMS and isinstance(self.book, codec.Book)
              and self.book.bits == BASE[self.name], "arm and projection mismatch")
        if self.name == "Z":
            codec._matrix(self.values, 160)
            _need(len(self.values) == PRIOR, "incorrect projection length")
        else:
            _need(isinstance(self.values, np.ndarray) and self.values.dtype == np.uint8
                  and self.values.shape == (PRIOR, codec.BYTES), "wrong archive geometry")
        _need(isinstance(self.confidence, np.ndarray) and self.confidence.dtype == np.uint8
              and self.confidence.shape == (PRIOR,), "invalid write bytes")
        for field in ("values", "confidence"):
            x = getattr(self, field).copy(order="C")
            x.flags.writeable = False
            object.__setattr__(self, field, x)

    def old(self):
        return (self.confidence.astype(np.float64) * 16. / 255.).astype(np.float32)

    def dot(self, current):
        if self.name == "Z":
            return codec.exact(self.book, self.values, current)
        return codec.scores(self.book, self.values, current, scale=self.name == "A")


def close(books, name, earlier, surprise):
    """Encode only closed events. T is a misalignment control on the closed archive."""
    _features(earlier, PRIOR)
    _surprise(surprise, PRIOR)
    _need(type(name) is str and name in ARMS, "invalid arm")
    book = books[BASE[name]]
    confidence = np.rint(surprise.astype(np.float64) * 255. / 16.).astype(np.uint8)
    if name == "Z":
        values = codec.projected(book, earlier)
    else:
        values = codec.encode(book, earlier)
    if name == "T":
        values = np.roll(values, PRIOR // 2, axis=0)
    return Archive(name, book, values, confidence)


class Reader:
    """Append local address scores to old scores. Opportunity estimates see only local keys."""

    def __init__(self, t, parent, recent, store, matrices):
        _features(recent, LOCAL)
        _need(isinstance(store, Archive) and len(parent["ordinal"]) == PRIOR + LOCAL,
              "wrong address archive")
        _need(parent["parent"].shape == (TARGETS, len(parent["r"]["words"])), "wrong native trace")
        self.t, self.parent, self.recent = t, parent, recent
        self.store, self.matrices = store, matrices

    def address(self, keys, words, o, n, matrices):
        _need(keys is self.recent and matrices is self.matrices and n == TARGETS
              and o is self.parent["ordinal"] and words is self.parent["r"]["words"],
              "wrong model context")
        local = self.t.address(keys, words, o[PRIOR:], n, matrices)
        earlier = self.store.dot(keys[-n-2:])
        return dict(dot=np.concatenate((earlier, local["dot"]), axis=1),
                    old=np.concatenate((self.store.old(), local["old"])), now=local["now"],
                    indices=np.concatenate((o[:PRIOR], local["indices"])))

    def build(self, profiles):
        run = bind(self.t.build, address=self.address)
        return run(self.parent, self.recent, profiles, self.matrices)

    def evidence(self, ids, mode, bundle):
        return semantic_crop.evidence(self.t, self.parent, self.recent, ids, mode, bundle, self.matrices)
