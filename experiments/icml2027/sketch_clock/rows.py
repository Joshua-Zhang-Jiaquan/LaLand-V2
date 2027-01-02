"""One bounded row with no target, future state matrix or accepted-ID transcript."""

from typing import NamedTuple

import numpy as np

from confirmation_training.binding import bind
from sketch_index import VOCAB
from sketch_law import Batch, predict
from sketch_trial import addresses, features
from sketch_trial.projection import feedback, require

# The upstream functions index a block of 256 rows. The only changed global
# for each private copy is the number of rows. No installed model is modified.
_order = bind(addresses.native_order, N=1)
_posted = bind(features._posted, N=1)


class Native(NamedTuple):
    top: np.ndarray
    lp: np.ndarray
    entropy: np.ndarray
    rank: np.ndarray
    scores: np.ndarray


class TraceMap:
    """Adapt a ragged offline score table to a causal, per-word native score lookup."""

    def __init__(self, trace, prompt):
        self.rank = np.full(VOCAB, -1, np.int32)
        self.known = int(trace["nknown"][0])
        require(0 < self.known <= len(prompt), "bad initial dictionary size")
        first = trace["first"][:self.known]
        require(first.dtype.kind in "iu" and first[0] == 0 and first[-1] < len(prompt)
                and (first[1:] > first[:-1]).all(), "invalid committed dictionary")
        ids = prompt[first]
        require(np.array_equal(ids, trace["words"][:self.known]), "wrong prompt columns")
        self.rank[ids] = np.arange(self.known, dtype=np.int32)

    def row(self, trace, i):
        require(self.known == trace["nknown"][i], "shifted dictionary")
        values = {k: trace[k][i:i+1] for k in ("top_id", "top_lp", "pred", "high")}
        top, lp = _order(values)
        entropy = trace["entropy"][i:i+1]
        scores = trace["dictionary"][i, :self.known]
        require(entropy.dtype == np.float64 and np.isfinite(entropy[0]) and entropy[0] >= 0
                and scores.shape == (self.known,) and scores.dtype == np.float32, "bad scores")
        return Native(top, lp, entropy, self.rank, scores)

    def accept(self, trace, token, position, final):
        """Extend the trace adapter after seeing a novel ID, never during prediction."""
        if self.rank[token] < 0 and not final:
            j = self.known
            require(trace["words"][j] == token and trace["first"][j] == position,
                    "misaligned accepted word")
            self.rank[token] = j
            self.known += 1


class Read(NamedTuple):
    ids: np.ndarray
    positions: np.ndarray
    prior: np.ndarray
    exact: np.ndarray
    agree: np.ndarray
    count: np.ndarray
    last: np.ndarray


def _fetch(index, positions, code, leading=None):
    pos = positions.ravel()
    ids, prior, exact, agree = index.evidence(pos, code)
    if leading is not None:
        ids = np.concatenate((leading, ids))
    counts, last = index.stats(ids)
    return Read(ids, pos, prior, exact, agree, counts, last)


def _propose(data, native, frequency, t, cap, contextual):
    """Single-row specialization of sketch_trial.features.propose.

    Reuse the exact collision/channel reducer and recency transform. Only the
    current row's addresses and score columns are visible. Validate the fitted
    frequency table once per request rather than once per token.
    """
    ids, pos, _, exact, agree, counts, last = data
    top, scores, entropy, rank, known = native
    raw = addresses.Addresses(ids[None], pos[None], exact[None], agree[None], counts[None],
                              last[None], top, scores, cap)
    reserve = top[:, 15].astype(np.int32)
    keep = (pos >= 0) & (ids[15:] != reserve[0])
    valid = np.ones_like(ids, np.bool_)
    valid[15:] = keep
    term, first, inverse = np.unique(ids[valid], return_index=True, return_inverse=True)
    term = term.astype(np.int32)
    row = np.zeros(len(term), np.int32)
    place = np.full(len(ids), -1, np.int32)
    place[valid] = inverse.reshape(-1)
    slot = np.flatnonzero(valid)[first]
    require(15 <= len(term) <= len(ids) <= 111 and not (term == reserve[0]).any(),
            "invalid candidate set")

    lp = np.empty(len(term), np.float64)
    leading = slot < 15
    lp[leading] = scores[0, slot[leading]]
    old = ~leading
    col = rank[term[old]]
    require(((col >= 0) & (col < len(known))).all(), "uncommitted score lookup")
    lp[old] = known[col]
    count, last = counts[slot], last[slot]
    seen = count > 0
    require(seen[old].all() and np.array_equal(seen, last >= 0)
            and (count <= t).all(), "count mismatch")
    # A one-row stream has length t+1. Changing the radix in _posted leaves
    # the lexicographic order (suffix length, bit agreement, position) exact.
    rep, n, suffix, mean, best, newest, channels = _posted(
        raw, keep[None], row, place[None], term, t+1, contextual)
    require((n <= count).all() and (newest <= last).all(), "unexpected posting")
    lex, sem, extra = channels
    posted = n > 0
    common = frequency[term]
    surprise = np.minimum(1., -lp/16.)
    peak = np.minimum(1., -scores[row, 0]/8.)
    uncertainty = entropy[row]/12.
    freq = np.log2(1. + count)/12.
    recent = features._recent(t+row, last)
    span = suffix/16.
    x = (
        np.ones(len(term)), surprise, surprise**2, slot == 0, leading,
        np.where(leading, 1. / (1. + slot), 0.), peak, uncertainty, common,
        seen, freq, recent, freq*recent, posted, np.log2(1. + n)/7.,
        features._recent(t+row, newest), span, suffix >= 1, suffix >= 2, suffix >= 4,
        suffix >= 8, suffix == 16, mean, best, lex, sem, extra, sem & ~lex,
        extra & ~sem & ~lex, surprise*freq, surprise*recent, surprise*span,
        surprise*best, surprise*posted, uncertainty*posted, freq*span,
        span*best, recent*span, (1. - common)*best, (1. - common)*span,
    )
    require(len(x) == len(features.FEATURES) == 40, "different feature schema")
    law = Batch(np.array([0, len(term)], np.int32), term, lp,
                np.column_stack(x).astype(np.float32), top=top[:, 0].astype(np.int32),
                high=scores[:, 0], residual_top=reserve, residual_high=scores[:, 15])
    return features.Proposal(law, rep, reserve, keep.sum(keepdims=True),
                             n.sum(keepdims=True), posted.sum(keepdims=True), cap)


def _revise(first, proposal, forecast, real, key):
    """Translate representatives into the prior codes already returned by evidence."""
    rep = proposal.representative
    active = rep >= 0
    mapped = np.full_like(rep, -1)
    slots = np.argsort(first.positions)
    which = np.searchsorted(first.positions[slots], rep[active])
    require((which < len(slots)).all()
            and np.array_equal(first.positions[slots[which]], rep[active]), "missing representative")
    mapped[active] = slots[which]
    # feedback expects an array including one final, ineligible current code.
    compact = np.append(first.prior, key)
    return feedback(real, proposal.batch.ptr, mapped, compact, forecast.listed)[0]


def forecast(index, state, native, transform, weights, mode, mark):
    """Predict without accepting a word. F and R each evaluate S exactly once."""
    t = index.position
    keys, real = transform.apply(state, suffix=1)
    key = keys[0]
    mark("query_projection")
    positions = index.lexical() if mode == "L" else index.first(key)
    initial = _fetch(index, positions, key, native.top[0, :15])
    if mode == "L":
        initial.agree.fill(0)
    mark("first_retrieval")
    proposal = _propose(initial, native, transform.frequency, t, index.nbytes, mode != "L")
    mark("first_features")
    law = predict(proposal.batch, weights["L" if mode == "L" else "S"])
    mark("first_prediction")
    if mode in ("L", "S"):
        return key, None, None, (proposal, law)
    second = key
    if mode == "R":
        second = _revise(initial, proposal, law, real, key)
        mark("feedback")
    # Use the original key for agreement. Read only the additional 32 slots.
    extra = _fetch(index, index.second(second), key)
    full = Read(*(np.concatenate(pair) for pair in zip(initial, extra, strict=True)))
    mark("second_retrieval")
    final = _propose(full, native, transform.frequency, t, index.nbytes, True)
    mark("second_features")
    revised = predict(final.batch, weights[mode])
    mark("second_prediction")
    return key, second, (proposal, law), (final, revised)
