"""Paired neural and direct-scan controls, timed requests and private block replay."""

from functools import partial
from hashlib import sha256
import sys

import numpy as np

from backoff_state import EMPTY, lookup
from calibrated_cache import State
from calibrated_latency.request import direct, measure, scores
from dual_greedy import Projection
from suffix_cache import oracle

from . import NEURAL, PROMPT, STEPS, check, pin, wire
from .meter import expected, observe, opened


def _feed(digest, a, b):
    """Compare typed bytes directly. Preserve signed zeros and masked -inf pointer terms."""
    check(a.logits.dtype == b.logits.dtype and a.logits.shape == b.logits.shape
          and len(a.pointer) == len(b.pointer) == len(a.ids) == len(b.ids)
          and len(a.valid) == len(b.valid) == len(a.ids), "changed emission geometry")
    for left, right, dtype in ((a.logits, b.logits, None), (a.ids, b.ids, "<i8"),
                               (a.valid, b.valid, "?"), (a.pointer, b.pointer, "<f8"),
                               ((a.log_keep, a.log_copy), (b.log_keep, b.log_copy), "<f8")):
        x, y = np.asarray(left, dtype=dtype), np.asarray(right, dtype=dtype)
        check(x.shape == y.shape and np.array_equal(x.view("u1"), y.view("u1")),
              "neural emission bytes changed")
        digest.update(f"{x.shape} {x.dtype.str}\0".encode())
        digest.update(x.tobytes())


def control(raw, prepared, n, x, y):
    """Untimed. Both forecasts are fixed before the next accepted ID is read."""
    digest = sha256()
    serial, state = [], State()
    seen = np.empty(PROMPT + STEPS, dtype="<u4")
    seen[:PROMPT] = x
    with opened(prepared, n) as trial, observe(raw, trial, n) as calls:
        raw.prefill(x[-NEURAL:])
        trial.prefill(map(int, x[-NEURAL:]))
        for i in range(STEPS):
            a, b = raw.emit(), trial.emit()
            _feed(digest, a, b)
            projection = Projection(a, raw.vocab, (), 0.)
            native = projection.greedy("base")
            history = seen[:PROMPT+i]
            exact = oracle._scan(history)
            f = state.predict(exact, EMPTY if exact else lookup.scan(history), len(history))
            support = set(projection.candidates).union(j for j, _ in f.atoms)
            best = min(support, key=lambda j: (f.loss(j, projection.scores(j).base), j))
            token = int(y[i])
            nll = projection.scores(token).base
            calibrated, state = f.observe(token, nll)
            serial.append([native, nll, best, calibrated])
            del a, b, projection
            seen[PROMPT+i] = token
            raw.append(token)
            trial.append(token)
        check(raw.position == trial.position == NEURAL + STEPS, "lost an acceptance")
    return dict(serial=serial, emissions=digest.hexdigest(), calls=calls)


def _case(identity, doc):
    domain, slot, index, _ = identity
    check(doc.dtype == np.dtype("<u4") and doc.shape == (16384,) and not doc.flags.writeable,
          "expected one immutable document")
    return dict(domain=domain, slot=slot, index=index,
                stream=sha256(doc[:PROMPT+STEPS].tobytes()).hexdigest())


def audit(block, identity, doc):
    """Recheck controls, clocks and forecast traces without opening a model."""
    case = _case(identity, doc)
    check(type(block) is dict and set(block) == set(case) | {"setup", "controls", "runs"}
          and wire({k: block[k] for k in case}) == wire(case)
          and type(block["runs"]) is list and len(block["runs"]) == 4
          and set(block["controls"]) == {"1", "2"}, "wrong document or path coverage")
    x, y = doc[:PROMPT], doc[PROMPT:PROMPT+STEPS]
    errors = []
    for key, c in block["controls"].items():
        events = expected(int(key))
        check(set(c) == {"serial", "emissions", "calls"} and pin(c["emissions"])
              and wire(c["calls"]) == wire(dict(control=events, prepared=events)),
              "missing neural control")
        scores("C16", c["serial"], y)
        gold = direct(x, y, [r[1] for r in c["serial"]])
        errors.extend(abs(a[3] - b) for a, b in zip(c["serial"], gold, strict=True))
    check(len(errors) == 2*STEPS and all(v <= 1e-10 for v in errors), "calibration changed")
    for path, run in zip(identity[3], block["runs"], strict=True):
        kind, key = path.split("q")
        check(set(run) == {"path", "cpu", "wall", "nll", "hits", "serial", "index_bytes"}
              and run["path"] == path and type(run["index_bytes"]) is int
              and run["index_bytes"] == (262144 if kind == "C16" else 0),
              "changed order or index")
        ref = block["controls"][key]["serial"]
        want = ref if kind == "C16" else [v[:2] * 2 for v in ref]
        check(wire(run["serial"]) == wire(want)
              and wire({k: run[k] for k in ("hits", "nll")}) == wire(scores(kind, want, y)),
              "timed decisions, NLL or totals differ from control")
        for clock in ("cpu", "wall"):
            times = run[clock]
            check(type(times) is list and len(times) == 6
                  and all(type(t) is int and t > 0 for t in times)
                  and all(a < b for a, b in zip(times, times[1:])), "invalid request clock")
    return max(errors)


def run_block(identity, doc, plain, prepared, library, setup, *, single):
    case = _case(identity, doc)
    x, y = doc[:PROMPT], doc[PROMPT:PROMPT+STEPS]
    controls, runs = {}, []
    for n in ((1, 2) if not case["slot"] % 2 else (2, 1)):
        with plain() as raw:
            if n == 1:
                # Only the untimed cursor uses the independent F1-at-F2-weights model.
                raw.net = single
            controls[str(n)] = control(raw, prepared, n, x, y)
    check(sys.getprofile() is None, "instrumentation inside request timing")
    for path in identity[3]:
        kind, key = path.split("q")
        z = measure(partial(opened, prepared, int(key)), library, kind, x, y)
        z.update(path=path, **scores(kind, z["serial"], y))
        runs.append(z)
    block = dict(case, setup=setup, controls=controls, runs=runs)
    audit(block, identity, doc)
    return block
