"""Fixed feature map for a bounded set of causal candidates. No labels required."""

from dataclasses import dataclass

import numpy as np

from sketch_index import VOCAB
from sketch_law import Batch, predict
from .addresses import N, columns, labels, lookup
from .projection import feedback, require


FEATURES = (
    "intercept", "surprise", "surprise2", "winner", "leading", "inverse_rank",
    "maximum_surprise", "entropy", "train_frequency", "observed", "frequency",
    "recency", "frequency_recency", "posted", "posting_count", "posting_recency",
    "suffix", "one", "two", "four", "eight", "sixteen", "agreement", "best_agreement",
    "lexical", "semantic", "extra", "semantic_without_lexical", "extra_only",
    "surprise_frequency", "surprise_recency", "surprise_suffix", "surprise_agreement",
    "surprise_posting", "entropy_posting", "frequency_suffix", "suffix_agreement",
    "recency_suffix", "rarity_agreement", "rarity_suffix",
)


@dataclass(frozen=True)
class Proposal:
    batch: Batch
    representative: np.ndarray
    reserved: np.ndarray
    postings: np.ndarray
    unique: np.ndarray
    supported: np.ndarray
    capacity_bytes: int

    def observe(self, forecast, words, trace):
        """Compute post-prediction diagnostics only after the law has been formed."""
        require(forecast._batch is self.batch, "unbound prediction")
        y, actual = labels(words, trace)
        score = forecast.observe(y, actual)
        row = np.repeat(np.arange(N), np.diff(self.batch.ptr))
        offered = np.logical_or.reduceat(self.batch.words == y[row], self.batch.ptr[:-1])
        reserved = y == self.reserved
        rank = columns(words, trace)
        repeated = (rank[y] >= 0) & (rank[y] < trace["nknown"])
        require(not (offered & reserved).any(), "reserved ID was changed")
        return score, dict(offered=offered, reserved=reserved, repeated=repeated)


def _posted(raw, keep, row, place, term, length, contextual):
    """Combine duplicate postings, then keep one representative per word."""
    size = len(term)
    active, slot = np.nonzero(keep)
    pos = raw.positions[active, slot]
    # The same position may have been found under several suffix lengths or slices.
    channel = slot // 32
    group = place[active, slot + 15]
    require(np.array_equal(term[group], raw.ids[active, slot + 15])
            and np.array_equal(row[group], active), "misaligned posting")
    flags = np.zeros((3, size), np.bool_)
    flags[channel, group] = True
    _, take = np.unique(active.astype(np.int64) * length + pos, return_index=True)
    active, slot, pos, group = active[take], slot[take], pos[take], group[take]
    lengths, agree = raw.lengths[active, slot], raw.agreement[active, slot]
    require(((0 <= lengths) & (lengths <= 16) & (lengths <= pos)).all()
            and ((0 <= agree) & (agree <= 64)).all(), "invalid evidence")
    counts = np.bincount(group, minlength=size).astype(np.int32)
    age = length - N + active - pos
    require((age >= 1).all(), "uncommitted word")
    best = np.zeros(size, np.int64)
    # A base larger than every index makes this a strict lexicographic ordering.
    strength = (lengths.astype(np.int64) * 65 + agree) * (length + 1) + pos + 1
    np.maximum.at(best, group, strength)
    rep = ((best % (length + 1)) - 1).astype(np.int32)
    suffix = (best // (length + 1) // 65).astype(np.float64)
    best_bits = np.zeros(size, np.float64)
    np.maximum.at(best_bits, group, agree)
    mean_bits = np.bincount(group, weights=agree, minlength=size) / np.maximum(counts, 1)
    newest = np.full(size, -1, np.int32)
    np.maximum.at(newest, group, pos)
    posted = counts > 0
    require(np.array_equal(posted, rep >= 0) and np.array_equal(posted, flags.any(0)),
            "missing representative")
    if contextual:
        mean_bits = np.where(posted, mean_bits / 32. - 1., 0.)
        best_bits = np.where(posted, best_bits / 32. - 1., 0.)
    else:
        require(not flags[1:].any() and not best_bits.any(), "lexical reader used codes")
    return rep, counts, suffix, mean_bits, best_bits, newest, flags


def _recent(pos, last):
    """Use a constant horizon for all arms and all lengths."""
    age = pos - last
    require((age > 0).all(), "invalid last occurrence")
    return np.where(last < 0, 0., 1. - np.log2(age) / 19.)


def propose(words, codes, trace, frequency, mode, second=None):
    """Build all 256 ragged rows. No access to y, target, or the answer column."""
    raw = lookup(words, codes, trace, mode, second)
    vocab = columns(words, trace)
    entropy = trace["entropy"]
    require(frequency.dtype == np.float64 and frequency.shape == (VOCAB,)
            and (frequency >= 0).all() and (frequency <= 1).all()
            and entropy.shape == (N,) and entropy.dtype == np.float64
            and np.isfinite(entropy).all() and (entropy >= 0).all(), "invalid metadata")
    reserve = raw.leading[:, 15].astype(np.int32)
    keep = (raw.positions >= 0) & (raw.ids[:, 15:] != reserve[:, None])
    valid = np.ones_like(raw.ids, np.bool_)
    valid[:, 15:] = keep
    # Stable within-row order gives priority to the exact top-15 native scores.
    key = np.arange(N, dtype=np.int64)[:, None] * VOCAB + raw.ids
    keys, first, inverse = np.unique(key[valid], return_index=True, return_inverse=True)
    row = (keys // VOCAB).astype(np.int32)
    term = (keys % VOCAB).astype(np.int32)
    place = np.full_like(raw.ids, -1, dtype=np.int32)
    place[valid] = inverse.reshape(-1)
    slot = np.nonzero(valid)[1][first]
    ptr = np.r_[0, np.cumsum(np.bincount(row, minlength=N))].astype(np.int32)
    require(np.diff(ptr).min() >= 15 and np.diff(ptr).max() <= 111
            and not (term == reserve[row]).any(), "out of bounds candidate list")

    lp = np.empty(len(term), np.float64)
    leading = slot < 15
    lp[leading] = raw.leading_lp[row[leading], slot[leading]]
    old = ~leading
    col = vocab[term[old]]
    require(((col >= 0) & (col < trace["nknown"][row[old]])).all(), "future score access")
    lp[old] = trace["dictionary"][row[old], col]
    pos = len(words) - N + row
    count = raw.counts[row, slot]
    last = raw.last[row, slot]
    seen = count > 0
    require((seen[old]).all() and np.array_equal(seen, last >= 0)
            and (count <= pos).all(), "count mismatch")

    rep, posting_count, suffix, mean, best, newest, flags = _posted(
        raw, keep, row, place, term, len(words), mode != "L")
    require((posting_count <= count).all() and (newest <= last).all(),
            "evidence outside committed history")
    lex, sem, extra = flags
    posted = posting_count > 0
    common = frequency[term]
    surprise = np.minimum(1., -lp / 16.)
    peak = np.minimum(1., -trace["high"][row] / 8.)
    uncertainty = entropy[row] / 12.
    freq = np.log2(1. + count) / 12.
    recent = _recent(pos, last)
    span = suffix / 16.
    features = (
        np.ones(len(term)), surprise, surprise**2, slot == 0, leading,
        np.where(leading, 1. / (1. + slot), 0.), peak, uncertainty, common,
        seen, freq, recent, freq * recent, posted, np.log2(1. + posting_count) / 7.,
        _recent(pos, newest), span, suffix >= 1, suffix >= 2, suffix >= 4,
        suffix >= 8, suffix == 16, mean, best, lex, sem, extra, sem & ~lex,
        extra & ~sem & ~lex, surprise * freq, surprise * recent, surprise * span,
        surprise * best, surprise * posted, uncertainty * posted, freq * span,
        span * best, recent * span, (1. - common) * best, (1. - common) * span,
    )
    require(len(features) == len(FEATURES), "wrong feature map")
    X = np.column_stack(features).astype(np.float32)
    law = Batch(ptr, term, lp, X, top=raw.leading[:, 0].astype(np.int32),
                high=raw.leading_lp[:, 0], residual_top=reserve,
                residual_high=raw.leading_lp[:, 15])
    return Proposal(law, rep, reserve, keep.sum(1),
                    np.add.reduceat(posting_count, ptr[:-1]),
                    np.add.reduceat(posted, ptr[:-1]), raw.cap)


def revise(first, codes, real, theta):
    estimate = predict(first.batch, theta)
    return feedback(real, first.batch.ptr, first.representative, codes, estimate.listed)
