"""One serial F2 emission to a target-free native row for the bounded reader."""

from dataclasses import dataclass

import numpy as np

from dual_greedy import Emission, Projection, _id
from sketch_clock.rows import Native, _order
from sketch_index import VOCAB
from sketch_law import Forecast
from sketch_trial.projection import require

__all__ = ["Adapter", "Row"]


def _leading(lp, scratch, pred):
    """Partial selection with stable low-ID cutoff ties and the native winner first."""
    cut = len(lp) - 16
    scratch[:] = lp
    scratch.partition(cut)
    threshold = scratch[cut]
    above = np.flatnonzero(lp > threshold)
    tied = np.flatnonzero(lp == threshold)[:16-len(above)]
    ids = np.concatenate((above, tied))
    ids = ids[np.lexsort((ids, -lp[ids]))]
    # Keep the serial winner even if FP64 subtraction produced a new exact tie.
    return _order(dict(top_id=ids[None, :], top_lp=lp[ids][None, :],
                       pred=np.array([pred]), high=lp[ids[:1]]))


@dataclass(frozen=True, slots=True)
class Row:
    """Independent of the input logit buffer. Share this row across all read heads."""

    native: Native
    pred: int
    logp: np.ndarray

    def observe(self, law, token):
        """Check the ranked law before accepting an ID. Return native NLL and Score."""
        require(isinstance(law, Forecast) and law.pred is not None and law._batch.n == 1,
                "need one completed ranked forecast")
        b = law._batch
        ids = b.words
        top = self.native.top[0]
        require(15 <= len(ids) <= 143 and (ids >= 0).all() and (ids < len(self.logp)).all()
                and b._top[0] == self.pred and b._high[0] == self.logp[self.pred]
                and b._other[0] == top[15] and b._other_lp[0] == self.logp[top[15]],
                "wrong vocabulary or native ranking")
        leading = np.isin(ids, top[:15])
        require(leading.sum() == 15 and np.array_equal(
            b.logp, np.where(leading, self.logp[ids], self.native.scores[ids])),
            "wrong listed support or native scores")
        y = _id(token, len(self.logp))
        score = law.observe(np.array([y], dtype=np.int32), self.logp[y:y+1])
        return -float(self.logp[y]), score


class Adapter:
    """One reusable ID map. No labels, words, index state or previous rows retained."""

    __slots__ = ("identity",)

    def __init__(self, vocab=VOCAB):
        require(type(vocab) is int and 16 <= vocab <= VOCAB, "invalid vocabulary width")
        self.identity = np.arange(vocab, dtype=np.int32)
        self.identity.setflags(write=False)

    def project(self, emission):
        """Use the calibrated serial reader's normalization, including valid duplicates."""
        require(isinstance(emission, Emission), "expected one dual_greedy.Emission")
        size = len(self.identity)
        with np.errstate(under="ignore"):
            p = Projection(emission, size, (), 0.)
            pred = p.greedy("base")
            # Same subtraction order as Projection.scores. Unaddressed IDs get
            # only keep times the vocabulary distribution. No second softmax.
            lp = p.x.astype(np.float64, copy=True)
            lp -= p.peak
            lp -= p.normalizer
            lp += p.keep
            for word in p.copied:
                lp[word] = -p.scores(word).base
            require(np.isfinite(lp).all() and lp.min() >= np.finfo(np.float32).min
                    and lp.max() == lp[pred] == -p.scores(pred).base and lp[pred] <= 0.,
                    "invalid native score range or maximum")
            scratch = np.exp(lp)
            require(abs(float(scratch.sum()) - 1.) <= 2.e-10, "unnormalized native row")
            scratch *= lp
            entropy = np.array([-scratch.sum()])
            require(0. <= entropy[0] <= np.log(size) + 2.e-10, "invalid entropy")
            top, values = _leading(lp, scratch, pred)
            native = Native(top, values, entropy, self.identity, lp.astype(np.float32))
        for a in (lp, top, values, entropy, native.scores):
            a.setflags(write=False)
        return Row(native, pred, lp)
