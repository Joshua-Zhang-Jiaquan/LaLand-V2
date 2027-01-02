"""Frozen read paths. Report the exact candidate budget and tie behavior."""

import numpy as np

from sketch_law import predict
from .addresses import N
from .features import FEATURES
from .projection import require
from .training import _proposals, checksum


def zero_audit(batch, native, target, labels):
    """Keep the registered adjusted-ID tie break and count departures from native."""
    reset = predict(batch, np.zeros(len(FEATURES)))
    obs = reset.observe(labels, target)
    require(np.array_equal(batch._top, native), "native maximum was lost")
    err = np.abs(obs.nll + target)
    require(err.max() <= 2.e-6, "zero correction changed original loss")
    changed = reset.pred != native
    index = batch._find(reset.pred)
    offered = index >= 0
    require(np.array_equal(reset.pred[~offered], batch._other[~offered]),
            "unknown residual winner")
    value = batch._other_lp.copy()
    value[offered] = batch.logp[index[offered]]
    tied = changed & (value == batch._high)
    rounded = changed & ~tied
    ceiling = np.maximum(batch._high, batch._high.astype(np.float32))
    require(np.all((value >= batch._high) & (value <= ceiling)),
            "unexplained ranking change at zero")
    return dict(native_ties=int(tied.sum()), rounding_changes=int(rounded.sum()),
                maximum_loss_error=float(err.max()), zero_clipped=int(obs.clipped.sum()))


def evaluate(words, states, trace, transform, weights, *, verify=True):
    require(set(weights) == {"L", "S", "F", "R"}, "incomplete set of heads")
    for v in weights.values():
        checksum(v)
    paths, changes = _proposals(words, states, trace, transform,
                                ("L", "S", "F", "R"), weights["S"], verify)
    predictions = {k: predict(item.batch, weights[k]) for k, item in paths.items()}
    controls = {}
    result = {}
    for k, item in paths.items():
        output = predictions[k]
        obs, flags = item.observe(output, words, trace)
        b = item.batch
        counts = np.diff(b.ptr)
        require(np.all(item.supported <= item.unique) and np.all(item.unique <= item.postings)
                and np.all(item.postings <= {"L": 32, "S": 64, "F": 96, "R": 96}[k]),
                "invalid posting count")
        zero = zero_audit(b, trace["pred"], trace["target"], words[-N:].astype(np.int32))
        controls[k] = dict(
            postings=int(item.postings.sum()), unique=int(item.unique.sum()),
            distinct=int(item.supported.sum()), candidates=int(counts.sum()),
            maximum_candidates=int(counts.max()), index_bytes=item.capacity_bytes,
            probability_repairs=int((output.adjustment > 0).sum()),
            maximum_repair=float(output.adjustment.max()), clipped=int(obs.clipped.sum()), **zero)
        result[k] = (obs, flags)
    return result, dict(answers=N, changed_addresses=changes, controls=controls)


def summarize_controls(records):
    """Pool counts and maxima, separating native ties from reduced-precision scores."""
    require(records and all(r["answers"] == N for r in records), "incomplete controls")
    controls = {}
    for k in ("L", "S", "F", "R"):
        rows = [r["controls"][k] for r in records]
        require(len(set(r["index_bytes"] for r in rows)) == 1, "mixed index capacity")
        controls[k] = {f: (max if f.startswith("maximum") or f == "index_bytes" else sum)(
            row[f] for row in rows) for f in rows[0]}
    return dict(answers=len(records)*N,
                changed_addresses=sum(r["changed_addresses"] for r in records), controls=controls)
