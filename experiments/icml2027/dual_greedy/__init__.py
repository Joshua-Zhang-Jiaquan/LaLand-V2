"""CPU reference for streaming exact lexical reads over a neural copy head."""

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np

from suffix_cache.engine import LN2, N, check, distribution, mix, winners
from suffix_cache.index import Index


@dataclass(frozen=True)
class Emission:
    """One raw text-vocabulary projection and post-alignment head log terms."""

    logits: np.ndarray
    ids: tuple
    valid: tuple
    pointer: tuple
    log_keep: float
    log_copy: float


class Loss(NamedTuple):
    base: float
    fixed: float
    static: float
    posterior: float


@dataclass(frozen=True)
class Step:
    """ID is the accepted token. Losses are for that ID, before updating odds."""

    position: int
    id: int
    greedy: int
    nll: Loss
    prior_log_odds: float
    candidates: int
    lexical: bool


def _id(token, size):
    check(
        (type(token) is int or isinstance(token, np.integer)) and 0 <= token < size,
        "expected a text ID",
    )
    return int(token)


def _add(a, b):
    return float(np.logaddexp(a, b))


def _pointer(e, size):
    check(
        len(e.ids) == len(e.valid) == len(e.pointer) <= 32
        and math.isfinite(e.log_keep)
        and e.log_copy < math.inf
        and abs(_add(e.log_keep, e.log_copy)) <= 1e-5,
        "invalid aligned head",
    )
    mass = {}
    for token, valid, score in zip(e.ids, e.valid, e.pointer, strict=True):
        check(type(valid) is bool, "invalid address mask")
        if valid:
            token = _id(token, size)
            check(score < math.inf, "invalid pointer score")
            mass[token] = _add(mass.get(token, -math.inf), score)
    if not mass or e.log_copy == -math.inf:
        check(e.log_copy == -math.inf, "copy probability without a valid address")
        return 0.0, {}
    # Remove FP32 normalization residuals independently in the two simplexes.
    norm = float(np.logaddexp.reduce(list(mass.values())))
    check(abs(norm) <= 1e-5, "unnormalized pointer")
    gate = _add(e.log_keep, e.log_copy)
    return e.log_keep - gate, {
        k: (v - norm) + (e.log_copy - gate) for k, v in mass.items()
    }


def _vocab(x, size):
    check(
        type(x) is np.ndarray
        and x.shape == (size,)
        and x.flags.c_contiguous
        and x.dtype in (np.float32, np.float64),
        "expected one contiguous vocabulary projection",
    )
    top = int(x.argmax())
    peak = float(x[top])
    check(
        math.isfinite(peak) and math.isfinite(peak - float(x.min())),
        "invalid or unrepresentable logit range",
    )
    # Constant 8 KiB scratch at most. Never rescale or overwrite model logits.
    scratch = np.empty(min(1024, size), dtype=np.float64)

    def chunks():
        for i in range(0, size, len(scratch)):
            v = x[i : i + len(scratch)]
            tile = scratch[: len(v)]
            np.subtract(v, peak, dtype=np.float64, out=tile)
            np.exp(tile, out=tile)
            yield float(tile.sum())

    return top, peak, math.log(math.fsum(chunks()))


class Projection:
    """The only dense storage is a borrowed raw vocabulary vector."""

    def __init__(self, emission, size, postings, odds):
        check(
            type(size) is int and size > 0 and not math.isnan(odds),
            "invalid size or odds",
        )
        self.odds = odds
        self.x = emission.logits
        top, self.peak, self.normalizer = _vocab(self.x, size)
        self.keep, self.copied = _pointer(emission, size)
        self.suffix = {
            _id(k, size): math.log(p) for k, p in distribution(winners(postings))
        }
        self.candidates = tuple(sorted({top, *self.copied, *self.suffix}))

    def scores(self, token):
        token = _id(token, len(self.x))
        vocab = float(self.x[token]) - self.peak - self.normalizer
        lp = _add(self.keep + vocab, self.copied.get(token, -math.inf))
        check(math.isfinite(lp) and lp <= 1e-12, "invalid neural likelihood")
        # A final logaddexp may round just above zero for essentially unit mass.
        lp = min(0.0, lp)
        if not self.suffix:
            return Loss(*([-lp] * 4))
        lq = mix(lp, self.suffix.get(token, -math.inf), 0.0)
        return Loss(-lp, -lq, -mix(lp, lq, 0.0), -mix(lp, lq, self.odds))

    def greedy(self, rule="posterior"):
        check(rule in Loss._fields, "unknown decision rule")
        return min(self.candidates, key=lambda k: (getattr(self.scores(k), rule), k))


class Session:
    """One document, one fresh reader. The model sees accepted IDs only."""

    def __init__(self, reader, prefix=(), *, horizon=4096, rule="posterior"):
        check(
            reader.position == 0
            and type(reader.vocab) is int
            and reader.vocab > 0
            and rule in Loss._fields
            and type(horizon) is int
            and 16 <= horizon <= 65536,
            "invalid reader, rule or horizon",
        )
        self.reader = reader
        self.rule = rule
        self.index = Index(horizon)
        self.odds = 0.0
        self.count = 0
        if hasattr(reader, "prefill"):
            consumed = False

            def clean():
                nonlocal consumed
                for item in prefix:
                    token = _id(item, reader.vocab)
                    self.index.append(token)
                    yield token
                consumed = True

            reader.prefill(clean())
            check(
                consumed and reader.position == self.index.position,
                "incomplete prefill",
            )
        else:
            for token in prefix:
                self._append(_id(token, reader.vocab))

    def _append(self, token):
        self.reader.append(token)
        self.index.append(token)
        check(self.reader.position == self.index.position, "unmatched prefix")

    def _step(self, forced):
        pos = self.index.position
        check(self.reader.position == pos, "changed reader state")
        prior = self.odds if self.count % N else 0.0
        model = self.reader.emit()
        check(self.reader.position == pos, "prediction consumed a token")
        pred = Projection(model, self.reader.vocab, self.index.lookup(), prior)
        greedy = pred.greedy(self.rule)
        accepted = greedy if forced is None else forced
        losses = pred.scores(accepted)
        active = bool(pred.suffix)
        # Score first. Subtract log(2) exactly on misses even in the far tail.
        delta = 0.0
        if active:
            delta = losses.base - losses.fixed if accepted in pred.suffix else -LN2
        self._append(accepted)
        self.odds = prior + delta
        self.count += 1
        return Step(pos, accepted, greedy, losses, prior, len(pred.candidates), active)

    def teacher_forced(self, ids):
        for token in ids:
            yield self._step(_id(token, self.reader.vocab))

    def generate(self, count):
        check(type(count) is int and count >= 0, "expected a nonnegative ID count")
        for _ in range(count):
            yield self._step(None)
