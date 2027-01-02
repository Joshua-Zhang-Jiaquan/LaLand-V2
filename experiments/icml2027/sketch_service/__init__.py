"""End-to-end serial calls on a prepared CPU reader. Never retain native rows in a clock."""

from contextlib import ExitStack
import gc
from hashlib import sha256
from math import fsum, isfinite

import numpy as np

from calibrated_latency.request import measure as original, stamp
from sketch_clock import rows
from sketch_index import VOCAB
from sketch_lexical import Index as Lexical
from sketch_native import Adapter
from sketch_neural import Capture
from sketch_stream import LOCAL_PROMPT, LONG, PROMPT, Reader, _lexical
from sketch_trial.projection import require

PATHS = ("N4", "C16", "GL", "GR")
STEPS = 33
INDEX = dict(N4=0, C16=262144, GL=6244416, GR=7333976)


def schedule():
    """Use the first 16 histories. Rotate execution within every domain and slot."""
    for slot in range(4):
        for j in range(4):
            domain = (j + 2*slot) % 4
            order = tuple(PATHS[(k + slot + domain) % 4] for k in (0, 1, 3, 2))
            yield domain, slot, 4*slot + domain, order


def _inputs(position, words):
    require(type(position) is int and 0 <= position < 16 and type(words) is np.ndarray
            and words.shape == (LONG,) and words.dtype == np.uint32
            and not words.flags.writeable and int(words[:PROMPT].max()) < VOCAB, "wrong input")


def identity(position, words):
    _inputs(position, words)
    require(int(words[PROMPT:PROMPT+STEPS].max()) < VOCAB, "invalid acceptance")
    domain, slot, index, _ = tuple(schedule())[position]
    return dict(index=index, domain=domain, slot=slot,
                stream=sha256(words[:PROMPT+STEPS].astype("<u4", copy=False).tobytes()).hexdigest())


def _gl(prefix, lexical, row, transform, weights):
    require(lexical.position == prefix, "shifted lexical cursor")
    native = row.native
    data = rows._fetch(lexical, lexical.lexical(), 0, native.top[0, :15])
    return _lexical(data, native, transform, prefix, lexical.nbytes, weights["L"]).law


def _gr_prefix(engine, capture, x):
    h = capture.prefill(x[-LOCAL_PROMPT:])
    engine.prefill(x, h)


def _gr_emit(engine, capture, adapter):
    emission, state = capture.emit()
    row = adapter.project(emission)
    law = engine.forecast(state, row.native, dense=True)
    return row, law


def _sketch(open_reader, adapter, transform, weights, path, x, y):
    """Only the accepted prefix enters the predictors. Check each target after forecast."""
    require(path in ("GL", "GR"), "unknown trained path")
    marks, serial = [], []
    gc.collect()
    start = stamp()
    with ExitStack() as stack:
        cursor = stack.enter_context(open_reader())
        require(cursor.vocab == len(adapter.identity), "vocabulary mismatch")
        if path == "GR":
            capture = Capture(cursor)
            engine = stack.enter_context(Reader(transform, weights))
            _gr_prefix(engine, capture, x)
        else:
            cursor.prefill(map(int, x[-LOCAL_PROMPT:]))
            engine = stack.enter_context(Lexical(LONG))
            engine.extend(x, np.broadcast_to(np.uint64(0), len(x)))
        size = engine.nbytes
        marks.append(stamp())
        for i in range(STEPS):
            if path == "GR":
                row, law = _gr_emit(engine, capture, adapter)
            else:
                row = adapter.project(cursor.emit())
                law = _gl(PROMPT + i, engine, row, transform, weights)
            winner = int(law.pred[0])
            token = int(y[i])
            base, score = row.observe(law, token)
            require(winner == score.pred[0], "late greedy prediction")
            serial.append([row.pred, base, winner, float(score.nll[0])])
            del law, row, score
            if path == "GR":
                capture.accept(token)
                engine.accept(token)
            else:
                cursor.append(token)
                engine.append(token, 0)
            if i in (0, 7, 31, 32):
                marks.append(stamp())
        end = cursor.position, engine.position
    marks.append(stamp())
    require(end == (LOCAL_PROMPT+STEPS, PROMPT+STEPS), "missing commitment")
    clocks = {name: [m[j]-start[j] for m in marks] for j, name in enumerate(("cpu", "wall"))}
    return dict(path=path, serial=serial, index_bytes=size, **clocks)


def totals(serial, y):
    require(type(serial) is list and len(serial) == len(y) == STEPS, "incomplete forecast")
    for record in serial:
        require(type(record) is list and len(record) == 4
                and all(type(k) is int and 0 <= k < VOCAB for k in record[::2])
                and all(type(v) is float and isfinite(v) and v >= 0. for v in record[1::2]),
                "invalid decision")
    return dict(nll=fsum(v[3] for v in serial),
                hits=sum(int(w) == v[2] for w, v in zip(y, serial, strict=True)))


def timed(open_reader, library, adapter, transform, weights, path, x, y):
    require(path in PATHS and x.shape == (PROMPT,) and y.shape == (STEPS,)
            and x.dtype == y.dtype == np.uint32, "invalid request")
    if path in ("N4", "C16"):
        out = original(open_reader, library, path, x, y)
    else:
        out = _sketch(open_reader, adapter, transform, weights, path, x, y)
    require(out["index_bytes"] == INDEX[path], "wrong allocated index")
    out.update(totals(out["serial"], y))
    return out
