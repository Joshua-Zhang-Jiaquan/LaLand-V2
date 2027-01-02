"""R0 adapter for the prepared single-request F2 service and its saved controls."""

from functools import partial
from hashlib import sha256

import numpy as np

from confirmation_training.binding import bind
from query_latency.request import _feed
import sketch_neural as neural
import sketch_service as service
import sketch_service_pair as pair
from sketch_shared import storage
from sketch_stream.audit import _exact, _row
import sketch_stream_fast as fast
from sketch_trial.projection import require
from . import online

__all__ = ("Capture", "identity", "control", "run", "audit")

_START, _COUNT, _LOCAL = service.PROMPT, service.STEPS, service.LOCAL_PROMPT
_END = _START + _COUNT
_BYTES = storage(online.LONG, online.N)
_SKETCH = service._sketch
_READER, _FAST = online.Reader, online._fast


class Capture(neural.Capture):
    """Commit the 3,840 native prompt IDs. Capture only the subsequent emissions."""

    def prefill(self, ids):
        inner = self._get()
        neural._fresh(inner)
        neural._buffer(inner)
        require(type(ids) is np.ndarray and ids.shape == (_LOCAL,) and ids.dtype == np.uint32
                and ids.max() < self._vocab, "invalid F2 prompt")
        # Local F2 writes the same clean pages and lexical index with commit_only.
        # Neither its two reads nor the decoder contributes to this prompt carry.
        self._cursor.prefill(map(int, ids))
        carry = inner.state
        require(inner.position == _LOCAL and inner.read is None and neural._buffer(inner) == 0
                and carry is not None and carry.proposals is None and carry.latent is None
                and carry.keys.size(1) == carry.copy_ids.size(1) == _LOCAL // 16,
                "unexpected commit-only prompt carry")
        self._ready = True
        require(self._get() is inner, "changed F2 cursor")


def identity(index, words):
    """Use the original development index and only the consumed part of the stream."""
    case = pair.identity(index, words)
    del case["order"]
    return case


def _reference(ref, y):
    pair._fields(ref, ("native_calibrated", "GL", "R0", "emissions", "states",
                       "maximum_law_error"))
    # Reuse all validation of the original two decision lists. Hash the real R0 names.
    view = ref.copy()
    view["GR"] = view.pop("R0")
    pair._reference(view, y)
    a, b = ref["GL"][0], ref["R0"][0]
    require(a[0] == b[0] and abs(a[1] - b[1]) <= 1.e-12, "R0 must start from GL")
    return sha256(pair._wire(ref)).hexdigest()


def _bindings():
    pair._bindings()
    g = _FAST.__globals__
    require((_START, _LOCAL, _COUNT, online.N, _BYTES) == (16128, 3840, 33, 256, 7295576)
            and _SKETCH is service._sketch and _READER is online.Reader
            and _FAST is online._fast and _FAST.__code__ is fast.Reader.forecast.__code__
            and g["CUT"] == _START and g["Step"] is online._continuation
            and g["rows"] is fast._rows and g["predict"] is fast._predict
            and g["compose"] is fast._compose and g["_lexical"] is fast._lexical
            and Capture.emit is neural.Capture.emit and Capture.accept is neural.Capture.accept,
            "changed continuation service")


def _compare(a, b, first):
    """Check both key transitions, raw postings, complete laws and decisions off clock."""
    require(a.key == b.key and a.second == b.second and a.composition == b.composition
            and (a.second is None) == first and (a.composition is None) == first
            and tuple(a.laws) == tuple(b.laws) == (("GL",) if first else online.PATHS)
            and tuple(a.searches) == tuple(b.searches) == (("GL",) if first else online.PATHS[:-1]),
            "R0 search changed")
    for name in a.searches:
        left, right = a.searches[name], b.searches[name]
        require(left.law is a.laws[name] and right.law is b.laws[name]
                and left.proposal.capacity_bytes == right.proposal.capacity_bytes == _BYTES,
                "detached or wrong-sized search")
        for v, w in zip(left.read, right.read, strict=True):
            _exact(v, w)
        for field in ("representative", "reserved", "postings", "unique", "supported"):
            _exact(getattr(left.proposal, field), getattr(right.proposal, field))
    return max(_row(a.laws[k], b.laws[k], 0) for k in a.laws)


def _prompt_digest(open_reader, x):
    # The saved SHA-256 includes all prompt rows. Recover those only in a
    # separate untimed request. Prompt state bytes never reach the R0 index.
    with open_reader() as cursor:
        prefix = neural.Capture(cursor).prefill(x[-_LOCAL:])
        return sha256(prefix.tobytes())


def control(open_reader, adapter, transform, weights, x, y, *, saved):
    """Check 33 responses against an authenticated sketch_service.oracle control.

    Two sequential, clock-free requests. Supply immutable consumed uint32
    slices and the original control including GR. The reference R0 decisions
    come from the ordinary online reader. Its fast counterpart must reproduce
    them and all internal laws on the same dense native rows.
    """
    require(all(type(a) is np.ndarray and a.dtype == np.uint32 and a.shape == (n,)
                and not a.flags.writeable and a.max() < service.VOCAB
                for a, n in ((x, _START), (y, _COUNT))), "wrong control inputs")
    _bindings()
    inputs = pair._configuration(adapter, transform, weights)
    pin = pair._reference(saved, y)
    states = _prompt_digest(open_reader, x)
    emissions = sha256()
    result, worst = [], 0.
    with open_reader() as cursor, _READER(transform, weights) as base, \
            _READER(transform, weights, fast=True) as trial:
        grab = Capture(cursor)
        grab.prefill(x[-_LOCAL:])
        base.prefill(x)
        trial.prefill(x)
        for i in range(_COUNT):
            emission, bits = grab.emit()
            _feed(emissions, emission, emission)
            states.update(bits.tobytes())
            row = adapter.project(emission)
            law = base.forecast(bits, row.native, dense=True)
            quick = trial.forecast(bits, row.native, dense=True)
            active = "GR" if i else "GL"
            require(base.pending.laws[active] is law and trial.pending.laws[active] is quick,
                    "wrong R0 active law")
            worst = max(worst, _compare(trial.pending, base.pending, i == 0))
            token = int(y[i])
            native, score = row.observe(law, token)
            _, gl = row.observe(base.pending.laws["GL"], token)
            gold = saved["GL"][i]
            require(saved["native_calibrated"][i][:2] == [row.pred, native]
                    and int(gl.pred[0]) == gold[0] and abs(float(gl.nll[0]) - gold[1]) <= 1.e-12,
                    "changed native or GL decision")
            result.append([int(score.pred[0]), float(score.nll[0])])
            grab.accept(token)
            base.accept(token)
            trial.accept(token)
            del row, emission, law, quick
        require(grab.position == _LOCAL + _COUNT and base.position == trial.position == _END,
                "missing control acceptance")
    require(inputs == pair._configuration(adapter, transform, weights)
            and pin == pair._reference(saved, y), "changed control inputs")
    require(emissions.hexdigest() == saved["emissions"], "changed emission witness")
    require(states.hexdigest() == saved["states"], "changed state witness")
    ref = dict(native_calibrated=[v.copy() for v in saved["native_calibrated"]],
               GL=[v.copy() for v in saved["GL"]], R0=result,
               maximum_law_error=worst, emissions=emissions.hexdigest(), states=states.hexdigest())
    _reference(ref, y)
    return ref


def _prefix(engine, capture, x):
    require(type(capture) is Capture and engine._next is _FAST and engine._lexical is fast._lexical,
            "wrong R0 dispatch")
    capture.prefill(x[-_LOCAL:])
    engine.prefill(x)


def _emit(engine, capture, adapter):
    i = engine.position - _START
    row, law = service._gr_emit(engine, capture, adapter)
    step = engine.pending
    require(step.laws["GR" if i else "GL"] is law and (step.second is None) == (i == 0)
            and (step.composition is None) == (i == 0), "wrong continuation law")
    return row, law


class _Witness(pair._Witness):
    prefix = bind(pair._Witness.prefix, _PREFIX=_prefix)
    emit = bind(pair._Witness.emit, _EMIT=_emit)


def _route(witness):
    # Keep the original GR control flow and all six cumulative service marks.
    sketch = bind(_SKETCH, Reader=partial(_READER, fast=True), Capture=Capture,
                  _gr_prefix=witness.prefix, _gr_emit=witness.emit)
    return bind(service.timed, _sketch=sketch, INDEX={"GR": _BYTES}, PATHS=("GR",))


def audit(result, index, words, control):
    """Reconcile one complete R0 result with its consumed prefix and untimed control."""
    case = identity(index, words)
    pair._fields(result, (*case, "R0"))
    require(pair._wire({k: result[k] for k in case}) == pair._wire(case), "wrong history")
    y = words[_START:_END]
    reference = _reference(control, y)
    item = result["R0"]
    pair._fields(item, (*pair._RUN, "witness"))
    record = {k: item[k] for k in pair._RUN}
    require(record["path"] == "R0" and type(record["index_bytes"]) is int
            and record["index_bytes"] == _BYTES == 7295576
            and type(record["hits"]) is int and type(record["nll"]) is float
            and dict(hits=record["hits"], nll=record["nll"]) == service.totals(record["serial"], y),
            "wrong R0 record")
    for clock in ("cpu", "wall"):
        marks = record[clock]
        require(type(marks) is list and len(marks) == 6
                and all(type(t) is int and t > 0 for t in marks)
                and all(a < b for a, b in zip(marks, marks[1:])), "invalid cumulative clock")
    worst = 0.
    for actual, native, expected in zip(record["serial"], control["native_calibrated"],
                                        control["R0"], strict=True):
        require(actual[:2] == native[:2] and actual[2] == expected[0],
                "native or R0 decision changed")
        worst = max(worst, abs(actual[3] - expected[1]))
    require(worst <= 1.e-12 and abs(record["serial"][0][3] - control["GL"][0][1]) <= 1.e-12,
            "R0 loss disagrees with control")
    require(pair._wire(item["witness"]) == pair._wire(pair._receipt("R0", case, reference, record)),
            "wrong R0 dispatch receipt")
    return dict(law=control["maximum_law_error"], R0=worst)


def run(index, words, open_reader, adapter, transform, weights, *, control):
    """Run one fresh R0 request. Warm sketch_stream_fast before calling."""
    case = identity(index, words)
    x, y = words[:_START], words[_START:_END]
    ref = _reference(control, y)
    state = pair._configuration(adapter, transform, weights)
    caches = pair._warm()
    _bindings()
    witness = _Witness(_READER, adapter)
    timed = _route(witness)
    record = timed(open_reader, None, adapter, transform, weights, "GR", x, y)
    witness.released()
    _bindings()
    require(record["path"] == "GR" and caches == pair._warm()
            and state == pair._configuration(adapter, transform, weights)
            and case == identity(index, words) and ref == _reference(control, y),
            "changed R0 route or inputs")
    record["path"] = "R0"
    result = dict(case, R0=dict(record, witness=pair._receipt("R0", case, ref, record)))
    audit(result, index, words, control)
    return result
