"""Prefix-only candidate addresses for frozen 256-position decoder traces."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from sketch_index import Index, VOCAB
from .projection import require

N = 256
POLICIES = ("L", "S", "F", "R")


@dataclass(frozen=True)
class Addresses:
    ids: np.ndarray
    positions: np.ndarray
    lengths: np.ndarray
    agreement: np.ndarray
    counts: np.ndarray
    last: np.ndarray
    leading: np.ndarray
    leading_lp: np.ndarray
    cap: int


def native_order(trace):
    """Expose a strongest unlisted reference, even if all the other logits fall."""
    raw, lp = trace["top_id"], trace["top_lp"]
    winners = trace["pred"]
    require(raw.dtype.kind in "iu" and raw.shape == lp.shape == (N, 16)
            and winners.shape == trace["high"].shape == (N,)
            and winners.dtype.kind in "iu" and winners.min() >= 0 and winners.max() < VOCAB
            and lp.dtype == trace["high"].dtype == np.float64 and np.isfinite(lp).all()
            and np.array_equal(trace["high"], lp[:, 0]) and np.all(np.diff(lp, axis=1) <= 0.)
            and raw.min() >= 0 and raw.max() < VOCAB and lp.max() <= 0
            and np.all(np.diff(np.sort(raw.astype(np.int64), axis=1), axis=1) > 0),
            "wrong native ranking")
    ids = raw.astype(np.uint32, copy=True)
    values = lp.copy()
    for i in range(N):
        where = np.flatnonzero(ids[i] == winners[i])
        if not len(where):
            # An implementation may return different tied sets for top-2 and top-16.
            require(lp[i, 15] == lp[i, 0], "missing native maximum")
            j = 15
        else:
            j = int(where[0])
            require(lp[i, j] == lp[i, 0], "invalid top tie")
        if j:
            ids[i, 1:j + 1] = ids[i, :j].copy()
            ids[i, 0] = winners[i]
    return ids, values


def lookup(words, codes, trace, mode, second=None):
    """Precompute the same pre-acceptance probes used in serial decoding.

    The supplied decoder scores and codes must already be causal. Giving R the
    original codes in place of feedback is the required equal-query control.
    """
    require(mode in POLICIES and words.dtype == np.uint32 and words.ndim == 1
            and N < len(words) <= 524288 and words.max() < VOCAB and codes.dtype == np.uint64
            and codes.shape == words.shape, "wrong input stream")
    require((mode != "R" and second is None) or
            (mode == "R" and isinstance(second, np.ndarray)
             and second.shape == (N,) and second.dtype == np.uint64), "invalid second query")
    top, lp = native_order(trace)
    width = 32 if mode == "L" else 64 if mode == "S" else 96
    ids = np.zeros((N, width + 15), np.uint32)
    pos = np.full((N, width), -1, np.int32)
    lengths = np.zeros_like(pos)
    agreement = np.zeros_like(pos)
    counts = np.empty_like(ids)
    last = np.empty(ids.shape, np.int32)
    start = len(words) - N
    with Index(len(words)) as index:
        index.extend(words[:start], codes[:start])
        for i in range(N):
            t = start + i
            require(index.position == t, "shifted index")
            key = codes[t]
            first = index.lexical() if mode == "L" else index.first(key)
            pos[i, :first.size] = first.reshape(-1)
            if width == 96:
                pos[i, 64:] = index.second(key if mode == "F" else second[i]).reshape(-1)
            require(pos[i].min() >= -1 and pos[i].max() < t, "future address")
            live = pos[i] >= 0
            ids[i, :15] = top[i, :15]
            old, stored, lengths[i], agreement[i] = index.evidence(pos[i], key)
            require(np.array_equal(old[live], words[pos[i, live]]) and
                    np.array_equal(stored[live], codes[pos[i, live]]) and
                    (lengths[i, ~live] == 0).all() and (agreement[i, ~live] == 0).all(),
                    "different committed evidence")
            ids[i, 15:] = old
            if mode == "L":
                agreement[i].fill(0)
            counts[i], last[i] = index.stats(ids[i])
            require(last[i].max() < t, "future occurrence")
            index.append(words[t], key)
        require(index.position == len(words), "missing commit")
        limit = index.nbytes
    return Addresses(ids, pos, lengths, agreement, counts, last, top, lp, limit)


def columns(words, trace):
    """The offline dictionary maps IDs to their first occurrence, including suffix IDs."""
    vocabulary, first = trace["words"], trace["first"]
    require(vocabulary.ndim == 1 and vocabulary.shape == first.shape
            and vocabulary.dtype.kind in "iu" and first.dtype.kind in "iu"
            and len(vocabulary) > 0 and first[0] == 0 and first[-1] < len(words)-1
            and np.all(first[1:] > first[:-1]) and np.array_equal(words[first], vocabulary)
            and len(np.unique(vocabulary)) == len(vocabulary), "invalid dictionary")
    rank = np.full(VOCAB, -1, np.int32)
    rank[vocabulary] = np.arange(len(vocabulary))
    col = rank[words[:-1]]
    require((col >= 0).all() and (first[col] <= np.arange(len(col))).all(),
            "different first occurrence")
    known = np.searchsorted(first, np.arange(len(words)-N, len(words)), side="left")
    require(np.array_equal(trace["nknown"], known) and
            trace["dictionary"].shape == (N, len(vocabulary))
            and trace["dictionary"].dtype == np.float32 and
            str(trace["fingerprint"]) == sha256(words.astype("<u4").tobytes()).hexdigest(),
            "misaligned score table")
    return rank


def labels(words, trace):
    require(np.array_equal(words[-N:], trace["y"]) and trace["target"].dtype == np.float64
            and trace["target"].shape == (N,) and np.isfinite(trace["target"]).all()
            and (trace["target"] <= trace["high"]).all(), "wrong suffix")
    return words[-N:].astype(np.int32), trace["target"]
