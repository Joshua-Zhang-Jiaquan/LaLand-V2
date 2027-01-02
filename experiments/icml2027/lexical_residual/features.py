"""Add masked prompt agreements to a single unchanged global lexical proposal."""

import numpy as np

from confirmation_training.binding import bind
from sketch_index import VOCAB
import sketch_local as local
from sketch_trial.addresses import N
from sketch_trial.features import FEATURES
from sketch_trial.projection import require

__all__ = ("extract",)

_START = local.LONG - local.SMALL  # 12,288
_END = local.LONG - N  # 16,128
_COLUMNS = tuple(FEATURES.index(name) for name in ("surprise", "suffix", "recency"))


def _check_vector(x, dtype, length):
    require(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
            and x.dtype == dtype and x.shape == (length,), "wrong vector shape or dtype")


def _inputs(words, trace, frequency, prompt, active):
    _check_vector(words, np.uint32, local.LONG)
    _check_vector(prompt, np.uint64, _END - _START)
    _check_vector(active, np.uint64, N)
    _check_vector(frequency, np.float64, VOCAB)
    require(words.max() < VOCAB and (frequency >= 0.).all() and (frequency <= 1.).all(),
            "invalid token or training frequency")
    # The original proposal checks the first-seen dictionary, visible columns,
    # native top ranking and fingerprint. Expose only its causal trace fields.
    try:
        base = {k: trace[k] for k in local.FIELDS}
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ValueError("incomplete lexical trace") from exc
    for k, a in base.items():
        if k != "fingerprint":
            require(isinstance(a, np.ndarray) and not np.ma.isMaskedArray(a),
                    "invalid trace array")
    first = base["first"]
    require(first.ndim == 1 and first.dtype.kind in "iu" and first.size > 0
            and first.min() >= 0 and first.max() < local.LONG - 1
            and base["nknown"].dtype.kind in "iu", "invalid dictionary columns")
    return base


def _entries(raw, proposal):
    """Return aligned (query, local prompt position, global list entry) triples."""
    pos = raw.positions
    require(pos.shape == (N, 32) and (pos >= -1).all()
            and (pos < np.arange(_END, local.LONG)[:, None]).all(), "noncausal GL address")
    eligible = ((pos >= _START) & (pos < _END)
                & (raw.ids[:, 15:] != proposal.reserved[:, None]))
    row, slot = np.nonzero(eligible)
    loc = pos[row, slot]
    # Repeated suffix lengths may return the same source. A different
    # occurrence of the same word must still contribute to its mean.
    _, take = np.unique(row * local.LONG + loc, return_index=True)
    row, loc, slot = row[take], loc[take], slot[take]
    batch = proposal.batch
    keys = batch._row.astype(np.int64) * VOCAB + batch.words
    lookup = row * VOCAB + raw.ids[row, slot + 15]
    entry = np.searchsorted(keys, lookup)
    require((keys[1:] > keys[:-1]).all() and (entry < len(keys)).all()
            and np.array_equal(keys[entry], lookup), "unlisted lexical evidence")
    return row, loc - _START, entry


def _features(proposal, row, loc, entry, prompt, active):
    batch = proposal.batch
    size = len(batch.words)
    counts = np.bincount(entry, minlength=size).astype(np.int32)
    require((np.add.reduceat(counts, batch.ptr[:-1]) <= proposal.unique).all(),
            "too many distinct lexical positions")
    supported = counts > 0
    n = counts[supported]
    # Interactions use exactly the stored GL fields, promoted before products.
    x = batch.X[supported][:, _COLUMNS].astype(np.float64)
    surprise, suffix, recency = x.T
    codes = prompt[loc]
    query = active[row]
    z = {}
    for name, stored in (("aligned", codes), ("rotated", (codes << 16) | (codes >> 48))):
        xor = np.bitwise_xor(stored, query).view(np.uint8).reshape(-1, 8)
        a = 1. - np.unpackbits(xor, axis=1).sum(axis=1) / 32.
        sums = np.bincount(entry, weights=a, minlength=size)
        best = np.full(size, -np.inf)
        np.maximum.at(best, entry, a)
        m = best[supported]
        output = np.zeros((size, 6), np.float64)
        output[supported, 0] = 1.
        output[supported, 1] = sums[supported] / n
        output[supported, 2] = m
        output[supported, 3:] = m[:, None] * x
        z[name] = output
    control = np.zeros((size, 6), np.float64)
    control[supported, 0] = 1.
    control[supported, 1] = np.log2(1. + n) / 6.
    control[supported, 2:5] = x
    control[supported, 5] = suffix * surprise
    z["control"] = control
    return z, counts


def extract(words, trace, frequency, prompt, active):
    """Return (GL proposal, three feature matrices, distinct counts).

    Supply PS codes for words[12288:16128] and pre-emission query codes for
    the final 256 positions. The caller verifies both code streams' provenance.
    No outcome or revised address enters the extraction.
    """
    base = _inputs(words, trace, frequency, prompt, active)
    original = local.LEXICAL.__globals__["lookup"]
    captured = []

    def record(*args):
        raw = original(*args)
        captured.append(raw)
        return raw

    blank = np.broadcast_to(np.uint64(0), (local.LONG,))
    proposal = bind(local.LEXICAL, lookup=record)(words, blank, base, frequency, "L")
    require(len(captured) == 1, "expected exactly one GL lookup")
    row, loc, entry = _entries(captured[0], proposal)
    z, counts = _features(proposal, row, loc, entry, prompt, active)
    return proposal, z, counts
