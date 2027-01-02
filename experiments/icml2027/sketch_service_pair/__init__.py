"""Private pairs of fresh serial GR service requests. No earlier clocks are accepted.

The caller authenticates the model, inputs and checked receipts. Build and
warm both readers on generated inputs first. With the same open prepared
pool and one original Adapter, obtain a new untimed control per history via

    control = sketch_service.oracle.control(
        plain, pool.reader, adapter, transform, weights,
        words[:16128], words[16128:16161])
    block = run(index, words, pool.reader, adapter, transform, weights, control=control)
    errors = audit(block, index, words, control)

Here index is the original development row. Keep the control and block
private. Retry an interrupted pair in full. Each arm uses the two original
service clocks through prefill, acceptances 1, 8, 32, 33 and release.
"""

from hashlib import sha256
from json import dumps
from math import isfinite

import numpy as np

from calibrated_latency.request import stamp
from confirmation_training.binding import bind
from sketch_clock import rows
from sketch_compose import compose
import sketch_features
from sketch_law import predict
from sketch_native import Adapter
from sketch_neural import Capture
import sketch_service as service
import sketch_shared
import sketch_stream as original
import sketch_stream_fast as fast
from sketch_trial.projection import Transform, require


__all__ = ("order", "identity", "run", "audit")
_ARMS = ("original", "optimized")
_READERS = dict(original=original.Reader, optimized=fast.Reader)
_TIMED, _SKETCH = service.timed, service._sketch
_PREFIX, _EMIT = service._gr_prefix, service._gr_emit
_START, _END = service.PROMPT, service.PROMPT + service.STEPS
_RUN = ("path", "serial", "cpu", "wall", "index_bytes", "hits", "nll")
_POSITIONS = {index: p for p, (_, _, index, _) in enumerate(service.schedule())}


def _fields(value, names):
    require(type(value) is dict and value.keys() == set(names)
            and all(type(k) is str for k in value), "missing or unexpected fields")


def order(index):
    """Execution order for a zero-based development index, not a service slot."""
    require(type(index) is int and 0 <= index < 16, "invalid history index")
    return list(_ARMS if (index // 4 + index % 4) % 2 == 0 else _ARMS[::-1])


def identity(index, words):
    """Reuse the original prefix digest without inspecting the unaccepted tail."""
    visit = order(index)
    case = service.identity(_POSITIONS[index], words)
    require((case["index"], case["domain"], case["slot"]) == (index, index % 4, index // 4),
            "service index mapping changed")
    return dict(case, order=visit)


def _wire(obj):
    return dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _reference(control, y):
    # Only the independently computed oracle is allowed. Never take a clock
    # or substitute the GR predictions of a previous timed request.
    _fields(control, ("native_calibrated", "GL", "GR", "emissions", "states",
                      "maximum_law_error"))
    require(type(control["maximum_law_error"]) is float
            and 0 <= control["maximum_law_error"] <= 1.e-12
            and all(type(control[k]) is str and len(control[k]) == 64
                    and set(control[k]) <= set("0123456789abcdef")
                    for k in ("emissions", "states")), "invalid independent control")
    service.totals(control["native_calibrated"], y)
    for key in ("GL", "GR"):
        seq = control[key]
        require(type(seq) is list and len(seq) == service.STEPS and all(
            type(r) is list and len(r) == 2 and type(r[0]) is int and 0 <= r[0] < service.VOCAB
            and type(r[1]) is float and isfinite(r[1]) and r[1] >= 0 for r in seq),
            "invalid oracle forecast")
    return sha256(_wire(control)).hexdigest()


def _bindings():
    """Reject a silent fallback before starting a clock."""
    require(service.timed is _TIMED and service._sketch is _SKETCH
            and _TIMED.__globals__["_sketch"] is _SKETCH
            and _SKETCH.__globals__["Reader"] is original.Reader
            and service._gr_prefix is _PREFIX and service._gr_emit is _EMIT
            and service.Capture is Capture and service.Adapter is Adapter
            and service.stamp is stamp and service.Reader is original.Reader is _READERS["original"]
            and fast.Reader is _READERS["optimized"] and fast.Reader is not original.Reader,
            "changed service bindings")
    slow, quick = original.Reader.forecast, fast.Reader.forecast
    g = quick.__globals__
    require(quick is not slow and quick.__code__ is slow.__code__
            and slow.__globals__["rows"] is rows and slow.__globals__["predict"] is predict
            and slow.__globals__["compose"] is compose
            and slow.__globals__["_lexical"] is service._lexical
            and g["rows"] is fast._rows and g["_lexical"] is fast._lexical
            and fast._lexical.__globals__["rows"] is fast._rows
            and fast._lexical.__globals__["predict"] is g["predict"] is fast._predict
            and g["compose"] is fast._compose and fast._rows._revise is fast._revise
            and fast._rows._propose is fast._propose
            and fast._propose.__code__ is sketch_features.propose.__code__
            and fast._propose.__globals__["Batch"] is fast._One, "changed GR implementation")


def _warm():
    caches = (sketch_shared._library.cache_info(), sketch_features._library.cache_info())
    require(all(c.currsize == 1 for c in caches), "call sketch_stream_fast.warm before timing")
    return tuple(c.misses for c in caches)


def _configuration(adapter, transform, weights):
    """Check common native and trained inputs off clock, including accidental edits."""
    require(type(adapter) is Adapter and type(transform) is Transform
            and type(adapter.identity) is np.ndarray and adapter.identity.dtype == np.int32
            and not adapter.identity.flags.writeable
            and np.array_equal(adapter.identity, np.arange(service.VOCAB, dtype=np.int32))
            and set(weights) == set("LSFR"), "wrong native adapter, transform or heads")
    h = sha256()
    for a, n in ((transform.center, 64), (transform.spread, 64),
                 (transform.frequency, service.VOCAB), *((weights[k], 40) for k in "LSFR")):
        require(isinstance(a, np.ndarray) and not np.ma.isMaskedArray(a)
                and a.shape == (n,) and a.dtype == np.float64
                and np.isfinite(a).all(), "invalid frozen arrays")
        h.update(np.ascontiguousarray(a))
    return h.digest()


class _Witness:
    """Identical hooks in both clocks. Retain no engine, capture or neural state."""

    def __init__(self, reader, adapter):
        self.reader, self.adapter = reader, adapter
        self.cursor = None
        self.calls = 0

    def prefix(self, engine, capture, x):
        require(self.cursor is None and type(engine) is self.reader and engine.position == 0,
                "unexpected GR prefill")
        cursor = self.cursor = capture._cursor
        self.owner = cursor._owner
        self.replica = self.owner._replica
        require(self.replica is not None and self.owner._current is cursor and cursor.position == 0,
                "expected a fresh prepared cursor")
        self.engine_id, self.capture_id = id(engine), id(capture)
        return _PREFIX(engine, capture, x)

    def emit(self, engine, capture, adapter):
        require(self.cursor is not None and type(engine) is self.reader
                and id(engine) == self.engine_id and id(capture) == self.capture_id
                and adapter is self.adapter, "GR route changed")
        self.calls += 1
        return _EMIT(engine, capture, adapter)

    def released(self):
        # Pool.reader expires exactly this small handle on exit. Holding the
        # handle lets us detect recycling without keeping the carry alive.
        require(self.cursor is not None and self.calls == service.STEPS
                and self.cursor._inner is None and self.owner._current is None
                and self.owner._replica is self.replica, "unwitnessed or incomplete GR request")


def _route(witness):
    # Both copies are necessary. Rebinding Reader in timed alone cannot
    # change the globals used by _sketch. Keep _gr_prefix and _gr_emit intact.
    sketch = bind(_SKETCH, Reader=witness.reader, _gr_prefix=witness.prefix,
                  _gr_emit=witness.emit)
    return bind(_TIMED, _sketch=sketch)


def _receipt(arm, case, reference, record):
    # Detect a misplaced arm, control or record on replay. The caller must
    # still authenticate stored pairs and the input and implementation pins.
    pin = sha256(_wire([arm, case, reference, record])).hexdigest()
    return dict(reader=arm, prefills=1, emissions=service.STEPS, digest=pin)


def _check_record(record, y, control):
    _fields(record, _RUN)
    require(record["path"] == "GR" and type(record["index_bytes"]) is int
            and record["index_bytes"] == service.INDEX["GR"] == 7333976
            and type(record["hits"]) is int and type(record["nll"]) is float
            and dict(hits=record["hits"], nll=record["nll"]) == service.totals(record["serial"], y),
            "wrong GR record")
    for clock in ("cpu", "wall"):
        times = record[clock]
        require(type(times) is list and len(times) == 6
                and all(type(t) is int and t > 0 for t in times)
                and all(a < b for a, b in zip(times, times[1:])), "invalid cumulative clock")
    worst = 0.
    for observed, native, expected in zip(record["serial"], control["native_calibrated"],
                                          control["GR"], strict=True):
        require(observed[:2] == native[:2] and observed[2] == expected[0],
                "native or GR decision changed")
        worst = max(worst, abs(observed[3] - expected[1]))
    require(worst <= 1.e-12, "GR loss disagrees with control")
    return worst


def audit(pair, index, words, control):
    """Recheck one private pair against its consumed prefix and independent control."""
    case = identity(index, words)
    _fields(pair, (*case, *_ARMS))
    require(type(pair["order"]) is list and _wire({k: pair[k] for k in case}) == _wire(case),
            "wrong history or execution order")
    y = words[_START:_END]
    reference = _reference(control, y)
    errors = dict(law=control["maximum_law_error"])
    for arm in _ARMS:
        item = pair[arm]
        _fields(item, (*_RUN, "witness"))
        record = {k: item[k] for k in _RUN}
        errors[arm] = _check_record(record, y, control)
        require(_wire(item["witness"]) == _wire(_receipt(arm, case, reference, record)),
                "wrong GR dispatch receipt")
    both = [(a[3], b[3]) for a, b in zip(pair["original"]["serial"],
                                          pair["optimized"]["serial"], strict=True)]
    errors["between"] = max(abs(a-b) for a, b in both)
    errors["byte_differences"] = sum(a.hex() != b.hex() for a, b in both)
    require(errors["between"] <= 1.e-12, "paired GR loss discrepancy")
    return errors


def run(index, words, open_reader, adapter, transform, weights, *, control):
    """Measure both arms on one prepared pool. Return only a complete checked pair.

    Warm the index and feature libraries with sketch_stream_fast.warm()
    before entering either clock. Control construction, binding checks,
    input fingerprints, postchecks and receipt hashes are outside timing.
    Each clock includes one prefix and 33 emission dispatch witnesses.
    """
    case = identity(index, words)
    x, y = words[:_START], words[_START:_END]
    reference = _reference(control, y)
    state = _configuration(adapter, transform, weights)
    caches = _warm()
    seen, results = [], {}
    for arm in case["order"]:
        _bindings()
        witness = _Witness(_READERS[arm], adapter)
        timed = _route(witness)
        record = timed(open_reader, None, adapter, transform, weights, "GR", x, y)
        witness.released()
        seen.append(witness)
        _bindings()
        require(caches == _warm() and state == _configuration(adapter, transform, weights)
                and case == identity(index, words) and reference == _reference(control, y),
                "changed libraries or paired inputs")
        _check_record(record, y, control)
        results[arm] = dict(record, witness=_receipt(arm, case, reference, record))
    a, b = seen
    require(a.owner is b.owner and a.replica is b.replica and a.cursor is not b.cursor,
            "expected two fresh requests on a single prepared replica")
    pair = dict(case, **results)
    audit(pair, index, words, control)
    return pair
