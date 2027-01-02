"""End-to-end assembly on authenticated S inputs. No labels or teacher in the feature map."""

from dataclasses import dataclass

import numpy as np

import competition
import sketch_law
from sketch_prefix import inputs
from sketch_trial.features import propose, Proposal

from . import MODES, _need, normalize, reference, scoring, trace

_LENGTH, _SUFFIX, _CROP = 16384, 256, 4096


@dataclass(frozen=True)
class Prepared:
    proposal: Proposal
    base: sketch_law.Forecast
    signals: dict
    allocated: dict
    discrepancies: dict

    def matrix(self, arm):
        _need(type(arm) is str and arm in self.signals, "missing evidence")
        return scoring.features(self.base, self.signals[arm])

    def forecasts(self, weights):
        """Complete every forecast with no argument for accepted suffix IDs."""
        _need(set(weights) == set(scoring.ARMS) and "P" in self.signals,
              "missing fit or crop")
        fields = {"O": self.base}
        for name in scoring.ARMS:
            fields[name] = scoring.predict(self.base, self.matrix(name), weights[name])
        fields["A"] = scoring.predict(self.base, self.matrix("K"), weights["T"])
        fields["P"] = scoring.predict(self.base, self.matrix("P"), weights["T"])
        _need(all(f._batch is self.proposal.batch for f in fields.values()), "list changed")
        return fields


def _compare(keys, words, batch, records, width, check):
    pos = len(words) - _SUFFIX + check
    history = slice(len(words) - width, pos)
    j = slice(int(batch.ptr[check]), int(batch.ptr[check + 1]))
    oracle = reference.solve(keys[history], words[history], keys[pos], batch.words[j])
    worst = max(float(np.max(abs(x[j] - oracle[m][1]), initial=0.))
                for m, x in records.items())
    _need(worst <= 1.e-10, "different direct and streaming reads")
    return worst


def prepare(words, states, native, transform, theta, once, *, crop=True, check=None):
    """Use the validated, shifted 16K state trace. The crop is a separate diagnostic run."""
    _need(len(words) == _LENGTH and type(crop) is bool and
          (check is None or (type(check) is int and 0 <= check < _SUFFIX)), "wrong panel")
    stream, states, source = inputs(words, states, native)
    codes, dense = transform.apply(states, suffix=len(stream))
    q = propose(stream, codes, source, transform.frequency, "S")
    b = q.batch
    _need(b.n == _SUFFIX and np.diff(b.ptr).min() >= 15 and np.diff(b.ptr).max() <= 79
          and q.postings.max() <= 64, "unbounded support")
    o = competition.predict(b, theta, once, "once")
    ids = stream.astype(np.int32)
    keys = normalize(dense)
    all_reads, size = trace(keys, ids, b.ptr, b.words)
    evidence = dict(zip(("K", "T", "E"), (all_reads[m] for m in MODES), strict=True))
    evidence["D"] = None
    allocated = {"full_prefix": size}
    errors = {}
    if check is not None:
        errors["full_prefix"] = _compare(keys, ids, b, all_reads, _LENGTH, check)
    if crop:
        short, n = trace(keys, ids, b.ptr, b.words, width=_CROP, modes=("two",))
        evidence["P"] = short["two"]
        allocated["short_prefix"] = n
        if check is not None:
            errors["short_prefix"] = _compare(keys, ids, b, short, _CROP, check)
    return Prepared(q, o, evidence, allocated, errors)
