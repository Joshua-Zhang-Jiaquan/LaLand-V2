"""Untimed checks. No corpus choice, private storage or clock code."""

from hashlib import sha256
from math import isfinite

import numpy as np

from backoff_state import EMPTY, lookup
from calibrated_cache import State
from calibrated_latency.request import direct
from dual_greedy import Projection
from query_latency.request import _feed
from sketch_local import build
from sketch_stream import SHORT
from sketch_stream.audit import _row
from suffix_cache import oracle

from . import (Capture, INDEX, LOCAL_PROMPT, LONG, PATHS, PROMPT, Reader, STEPS,
               VOCAB, _inputs, identity, require, schedule, timed, totals)


class Prefix:
    """Write a compact independent score table, then pad the unscored tail for bulk replay."""

    def __init__(self, x, bits):
        n = LONG - PROMPT
        self.w = np.empty(LONG, np.uint32)
        self.w[:PROMPT] = x
        self.h = np.empty((SHORT, 640), np.uint16)
        self.h[:LOCAL_PROMPT] = bits
        self.r = dict(top_id=np.empty((n, 16), np.uint32), top_lp=np.empty((n, 16)),
                      high=np.empty(n), pred=np.empty(n, np.int32), entropy=np.empty(n),
                      target=np.empty(n), nknown=np.empty(n, np.int32))
        self.table = np.full((n, PROMPT + STEPS), np.nan, np.float32)
        self.i = 0
        self._open = None

    def emit(self, hidden, row):
        i = self.i
        require(self._open is None and i < STEPS, "wrong oracle order")
        self.h[LOCAL_PROMPT+i] = hidden[0]
        t = PROMPT + i
        first = np.sort(np.unique(self.w[:t], return_index=True)[1])
        known = self.w[first]
        v = self.r
        v["nknown"][i] = len(known)
        v["top_id"][i] = row.native.top[0]
        v["top_lp"][i] = row.native.lp[0]
        v["high"][i] = row.logp[row.pred]
        v["pred"][i] = row.pred
        v["entropy"][i] = row.native.entropy[0]
        self.table[i, :len(known)] = row.logp[known].astype(np.float32)
        self._open = row

    def accept(self, token):
        require(self._open is not None, "missing oracle forecast")
        self.r["target"][self.i] = self._open.logp[token]
        self.w[PROMPT+self.i] = token
        self.i += 1
        if self.i == STEPS:
            # Reuse the last row so even the final newly accepted ID has a score
            # in the synthetic tail. Nothing beyond the 33 accepts is inspected.
            w, r = self.w, self.r
            w[PROMPT+STEPS:] = token
            self.h[LOCAL_PROMPT+STEPS:] = self.h[LOCAL_PROMPT+STEPS-1]
            for a in r.values():
                a[STEPS:] = a[STEPS-1]
            first = np.sort(np.unique(w[:-1], return_index=True)[1]).astype(np.int32)
            words = w[first]
            r["nknown"][STEPS:] = len(words)
            self.table[STEPS:, :len(words)] = self._open.logp[words].astype(np.float32)
            r.update(words=words, first=first, dictionary=self.table[:, :len(words)],
                     fingerprint=sha256(w.astype("<u4", copy=False).tobytes()).hexdigest(),
                     y=w[PROMPT:].astype(np.int32))
        self._open = None

    def laws(self, transform, weights, captured):
        require(self._open is None and self.i == len(captured) == STEPS, "missing forecasts")
        panel = build(self.w, self.h, self.r, transform, weights)
        loss, _, _ = panel.observe(self.w, self.r)
        result = {}
        worst = 0.
        for k in ("GL", "LL", "LS", "LR", "GR"):
            ref = panel.forecasts[k]
            result[k] = []
            for i, pair in enumerate(captured):
                worst = max(worst, _row(pair[k], ref, i))
                result[k].append([int(ref.pred[i]), float(loss[k][i])])
        return {k: result[k] for k in ("GL", "GR")}, worst


def control(plain, prepared, adapter, t, weights, x, y):
    """Require the ordinary cursor and the key-producing cursor to agree exactly."""
    emissions = sha256()
    state = State()
    gold, captured = [], []
    with plain() as raw, prepared() as cursor, Reader(t, weights) as engine:
        raw.prefill(map(int, x[-LOCAL_PROMPT:]))
        grab = Capture(cursor)
        bits = grab.prefill(x[-LOCAL_PROMPT:])
        engine.prefill(x, bits)
        ref = Prefix(x, bits)
        for i in range(STEPS):
            a = raw.emit()
            b, bit = grab.emit()
            _feed(emissions, a, b)
            p = Projection(a, raw.vocab, (), 0.)
            row = adapter.project(b)
            require(p.greedy("base") == row.pred, "wrong native winner")
            ref.emit(bit, row)
            law = engine.forecast(bit, row.native, dense=True)
            pair = {k: engine.pending.searches[k].law for k in ("GL", "LL", "LS", "LR")}
            pair["GR"] = engine.pending.forecasts["GR"]
            captured.append(pair)
            require(pair["GR"] is law, "detached forecast")
            seen = ref.w[:PROMPT+i]
            exact = oracle._scan(seen)
            f = state.predict(exact, EMPTY if exact else lookup.scan(seen), len(seen))
            support = set(p.candidates).union(j for j, _ in f.atoms)
            greedy = min(support, key=lambda j: (f.loss(j, p.scores(j).base), j))
            token = int(y[i])
            nll = p.scores(token).base
            calibrated, state = f.observe(token, nll)
            require(nll == -row.logp[token], "target native score changed")
            gold.append([row.pred, nll, greedy, calibrated])
            ref.accept(token)
            engine.accept(token)
            raw.append(token)
            grab.accept(token)
            del a, b, row, p
        require(raw.position == grab.position == LOCAL_PROMPT + STEPS
                and engine.position == PROMPT + STEPS, "missing oracle acceptance")
    laws, worst = ref.laws(t, weights, captured)
    return dict(native_calibrated=gold, **laws, maximum_law_error=worst,
                emissions=emissions.hexdigest(), states=sha256(ref.h[:LOCAL_PROMPT+STEPS].tobytes()).hexdigest())


def audit(block, position, words):
    """Recheck the private block and each clock-free oracle comparison."""
    case = identity(position, words)
    require(set(block) == {*case, "control", "runs"} and all(block[k] == v for k, v in case.items())
            and type(block["runs"]) is list and len(block["runs"]) == 4, "invalid block")
    c = block["control"]
    require(set(c) == {"native_calibrated", "GL", "GR", "maximum_law_error", "emissions", "states"}
            and type(c["maximum_law_error"]) is float and 0. <= c["maximum_law_error"] <= 1.e-12
            and all(type(c[k]) is str and len(c[k]) == 64 and set(c[k]) <= set("0123456789abcdef")
                    for k in ("emissions", "states")), "invalid audit")
    x, y = words[:PROMPT], words[PROMPT:PROMPT+STEPS]
    gold = c["native_calibrated"]
    totals(gold, y)
    dec = direct(x, y, [item[1] for item in gold])
    calibrated = max(abs(a[3] - b) for a, b in zip(gold, dec, strict=True))
    require(calibrated <= 1.e-10, "decimal calibration discrepancy")
    diffs = []
    for name in ("GL", "GR"):
        require(type(c[name]) is list and len(c[name]) == STEPS
                and all(type(v) is list and len(v) == 2 and type(v[0]) is int
                        and 0 <= v[0] < VOCAB and type(v[1]) is float and isfinite(v[1])
                        and v[1] >= 0 for v in c[name]), "invalid sketch reference")
    for k, run in zip(tuple(schedule())[position][3], block["runs"], strict=True):
        require(set(run) == {"path", "serial", "cpu", "wall", "index_bytes", "nll", "hits"}
                and run["path"] == k and run["index_bytes"] == INDEX[k]
                and type(run["hits"]) is int and type(run["nll"]) is float
                and dict(nll=run["nll"], hits=run["hits"]) == totals(run["serial"], y), "bad clock record")
        for clock in ("cpu", "wall"):
            ns = run[clock]
            require(type(ns) is list and len(ns) == 6 and all(type(v) is int and v > 0 for v in ns)
                    and all(a < b for a, b in zip(ns, ns[1:])), "invalid elapsed times")
        for i, (observed, values) in enumerate(zip(run["serial"], gold, strict=True)):
            require(observed[:2] == values[:2], "changed native projection")
            if k in ("N4", "C16"):
                require(observed == (values if k == "C16" else values[:2]*2), "changed control")
            else:
                pred, nll = c[k][i]
                require(observed[2] == pred and abs(observed[3]-nll) <= 1.e-12, "changed sketch output")
                diffs.append(abs(observed[3]-nll))
    return dict(decimal=calibrated, law=c["maximum_law_error"], loss=max(diffs))


def run(position, words, plain, prepared, library, adapter, transform, weights):
    """One entire counterbalanced group, including all audits."""
    _inputs(position, words)
    x, y = words[:PROMPT], words[PROMPT:PROMPT+STEPS]
    ref = control(plain, prepared, adapter, transform, weights, x, y)
    order = tuple(schedule())[position][3]
    records = [timed(prepared, library, adapter, transform, weights, k, x, y) for k in order]
    block = dict(identity(position, words), control=ref, runs=records)
    audit(block, position, words)
    return block
