"""Transfer the local reader's correction relative to its lexical baseline."""

import numpy as np

import sketch_law as law

__all__ = ["compose"]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _keys(forecast, cap):
    _require(isinstance(forecast, law.Forecast) and isinstance(forecast._batch, law.Batch),
             "expected a sketch_law forecast")
    b = forecast._batch
    _require(b._top is not None and isinstance(forecast.pred, np.ndarray)
             and forecast.pred.shape == (b.n,) and forecast.pred.dtype.kind in "iu",
             "need a ranked forecast")
    widths = np.diff(b.ptr)
    _require(np.all((widths > 0) & (widths <= cap)), "invalid input width")
    d = forecast.delta
    _require(isinstance(d, np.ndarray) and d.dtype == np.float64 and d.shape == b.words.shape
             and np.isfinite(d).all() and (np.abs(d) <= law._BOUND).all(), "invalid input delta")
    return (b._row.astype(np.int64) << 32) | b.words


def _union(parts):
    keys = [_keys(f, cap) for f, cap in zip(parts, (47, 47, 111), strict=True)]
    ref = parts[0]._batch
    for f in parts[1:]:
        b = f._batch
        _require(b.n == ref.n and np.array_equal(b._top, ref._top)
                 and np.array_equal(b._high, ref._high)
                 and np.array_equal(b._other, ref._other)
                 and np.array_equal(b._other_lp, ref._other_lp), "different native ranking")

    union, first, inverse = np.unique(np.concatenate(keys), return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    row = union >> 32
    widths = np.bincount(row, minlength=ref.n)
    _require(widths.max() <= 143 and len(union) <= np.iinfo(np.int32).max, "union too large")
    where = np.split(inverse, [len(keys[0]), len(keys[0])+len(keys[1])])
    present = np.zeros((3, len(union)), bool)
    for mask, slots in zip(present, where, strict=True):
        mask[slots] = True
        _require(mask.sum() == len(slots), "duplicate listed word")
    _require(present[2, where[1]].all(), "local lexical support absent from reader")

    scores = np.concatenate([f._batch.logp for f in parts])
    logp = scores[first]
    _require(np.array_equal(logp[inverse], scores), "different native score for shared ID")
    # Words omitted by at least one input cannot exceed its residual maximum.
    # Dictionary log probabilities can be rounded to FP32 before storage.
    partial = ~present.all(axis=0)
    ceiling = ref._other_lp[row[partial]]
    newly_listed = logp[partial]
    _require(((newly_listed <= ceiling) | (newly_listed == ceiling.astype(np.float32))).all(),
             "omitted word exceeds reserved maximum")

    ptr = np.empty(ref.n+1, np.int32)
    ptr[0] = 0
    np.cumsum(widths, out=ptr[1:])
    batch = law.Batch(ptr, (union & 0xffffffff).astype(np.int32), logp,
                      np.zeros((len(union), 1), np.float32),
                      top=ref._top.copy(), high=ref._high.copy(),
                      residual_top=ref._other.copy(), residual_high=ref._other_lp.copy())
    return batch, where


def compose(global_lex, local_lex, local_reader):
    """Return a ranked Forecast on the sorted row-wise ID union and JSON counters.

    Inputs must be unmodified forecasts over the same native scores. Their
    deltas are already in log-weight units. Apply no further fitted transform.
    """
    b, (global_slots, local_slots, reader_slots) = _union((global_lex, local_lex, local_reader))
    delta = np.zeros(len(b.words), np.float64)
    delta[reader_slots] = local_reader.delta
    delta[local_slots] -= local_lex.delta
    delta[global_slots] += global_lex.delta
    outside = np.abs(delta) > law._BOUND
    np.clip(delta, -law._BOUND, law._BOUND, out=delta)

    # Batch has recomputed the native mass repair on the complete union.
    listed = np.exp(b.logp + delta)
    normalizer = b._rest + b._scale*b._sum(listed)
    _require(np.isfinite(normalizer).all() and (normalizer > 0.).all(), "invalid normalizer")
    listed *= (b._scale / normalizer)[b._row]
    residual = b._rest / normalizer
    _require(np.allclose(b._sum(listed)+residual, 1., rtol=0., atol=1e-12),
             "unnormalized composition")
    prediction = law._greedy(b, delta)
    logz = np.log(normalizer)
    for a in (listed, residual, logz, b._adjustment, b._scale, prediction, delta):
        a.setflags(write=False)
    result = law.Forecast(listed, residual, logz, b._adjustment, b._scale, prediction, delta, b)
    work = dict(rows=int(b.n), listed=len(delta), max_listed=int(np.diff(b.ptr).max()),
                clipped_entries=int(outside.sum()),
                clipped_rows=int(np.logical_or.reduceat(outside, b.ptr[:-1]).sum()),
                adjusted_rows=int((result.adjustment > 0).sum()),
                max_adjustment=float(result.adjustment.max()),
                sum_adjustment=float(result.adjustment.sum()))
    return result, work
