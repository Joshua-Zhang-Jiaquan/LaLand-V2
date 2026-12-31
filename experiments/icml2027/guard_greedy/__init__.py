"""Exact sparse greedy reference on one guarded recipient with a neural pointer."""

from dataclasses import dataclass
import math
from typing import NamedTuple

from dual_greedy import Projection as Neural, _id, check
from history_guard import Reader, _lse


class Loss(NamedTuple):
    base: float
    guarded: float


@dataclass(frozen=True)
class Step:
    position: int
    id: int
    greedy: int
    nll: Loss
    candidates: int
    pointer_ids: int
    lexical_ids: int
    admitted: bool


class Projection:
    """Borrow the logits and pool the trained pointer before applying the guard."""

    def __init__(self, emission, size, prediction):
        # Empty lexical row requests only the original FP64 vocabulary/pointer P.
        self.neural = Neural(emission, size, (), 0.0)
        self.keep = prediction.neural
        self.extra = {_id(k, size): v for k, v in prediction.extra}
        check(
            len(self.extra) == len(prediction.extra) <= 4
            and math.isfinite(self.keep)
            and self.keep <= 1e-12
            and all(math.isfinite(v) and v <= 1e-12 for v in self.extra.values())
            and abs(_lse([self.keep, *self.extra.values()])) <= 1e-12,
            "invalid guarded distribution",
        )
        self.candidates = tuple(sorted({*self.neural.candidates, *self.extra}))

    def scores(self, token):
        base = self.neural.scores(token).base
        terms = [self.keep - base]
        if token in self.extra:
            terms.append(self.extra[token])
        value = -_lse(terms)
        check(math.isfinite(value) and value >= -1e-12, "invalid guarded NLL")
        return Loss(base, max(0.0, value))

    def greedy(self):
        return min(self.candidates, key=lambda k: (self.scores(k).guarded, k))


class Session:
    """One fresh neural reader, one full index, one fixed crop and one prefix budget."""

    def __init__(self, reader, prefix, *, start, targets=256):
        check(
            reader.position == 0
            and type(reader.vocab) is int
            and reader.vocab > 0
            and type(targets) is int
            and 1 <= targets <= 256,
            "expected a fresh reader and at most 256 targets",
        )
        ids = tuple(_id(token, reader.vocab) for token in prefix)
        self.guard = Reader(ids, start, targets)
        self.reader = reader
        if hasattr(reader, "prefill"):
            reader.prefill(iter(ids))
        else:
            for token in ids:
                reader.append(token)
        check(reader.position == self.guard.index.position, "unaligned prefill")

    def _step(self, forced):
        pos = self.guard.index.position
        check(
            self.reader.position == pos and self.guard.remaining > 0,
            "exhausted or unaligned reader",
        )
        pred = self.guard.predict()
        emission = self.reader.emit()
        check(self.reader.position == pos, "projection consumed a token")
        projection = Projection(emission, self.reader.vocab, pred)
        greedy = projection.greedy()
        token = greedy if forced is None else forced
        nll = projection.scores(token)
        # The guard consumes P's NLL for the same ID the F2 reader commits.
        check(self.guard.observe(token, nll.base) == nll.guarded, "inconsistent guard score")
        self.reader.append(token)
        check(self.reader.position == self.guard.index.position == pos + 1, "unmatched accepted ID")
        return Step(
            pos,
            token,
            greedy,
            nll,
            len(projection.candidates),
            len(projection.neural.copied),
            len(projection.extra),
            pred.admitted,
        )

    def generate(self, count):
        check(type(count) is int and 0 <= count <= self.guard.remaining, "outside recipient budget")
        for _ in range(count):
            yield self._step(None)

    def teacher_forced(self, ids):
        for token in ids:
            yield self._step(_id(token, self.reader.vocab))
