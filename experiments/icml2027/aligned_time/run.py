"""Matched, full-context CPU timing and free generation checks on synthetic IDs."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import astuple
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from donor_65.run import load
from incremental_time.audit import clean
from prepared_inference.replica import _stamp
from prepared_time.run import emit, inspect as paired
from prepared_time.stats import ORDERS, summarize
from read_time_131 import Session as Native, fixture, verify_fixture, WIDTH, CHECKPOINT
from read_time_131.run import meter
from . import (
    DESIGN, PARENT, EVIDENCE, check, audit_checks, baseline, check_free, digest, files, verify
)
from .session import prepared, trial

inspect = bind(paired, trial=trial)


def generate(net, x, key):
    check(key in ("A", "D") and not net.training, "wrong generation request")
    cached = key == "D"
    stamp = _stamp(net)
    gc.collect()
    with ExitStack() as ctx:
        enter = ctx.enter_context
        enter(torch.inference_mode())
        enter(torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=not cached))
        if cached:
            session = enter(prepared(net)).session(x, "D", incremental=True)
        else:
            totals = enter(meter(net))
            session = Native(net, x, "D")
        before = dict(session.queries if cached else totals)
        steps = list(session.generate(64))
        if cached:
            after = session.queries
            pos = session.neural_position, session.lexical_position
            pending = session.pending
        else:
            after = dict(totals)
            pos = session.reader.base.position, session.index.position
            pending = session.reader.base.read is not None
        check(not pending and session.count == 64 and pos == (len(x) + 64,) * 2
              and [v.position for v in steps] == list(range(len(x), len(x) + 64))
              and all(v.id == v.greedy for v in steps)
              and after["reader"] - before["reader"] == 2
              and after["query"] - before["query"] == 4, "generation trace")
        del session
    check(stamp == _stamp(net), "model or hooks changed")
    return dict(signature=digest([astuple(r) for r in steps]),
                ids=digest([r.id for r in steps]), decisions=len(steps),
                queries=after["query"] - before["query"], cursor=pos[0])


def run(root):
    check(torch.get_num_threads() == 1, "unexpected thread count")
    refs, inputs, comparison = baseline()
    x, y = fixture()
    other = clean()
    check(dict(repeat=verify_fixture(x, y), clean=digest(other)) == inputs,
          "changed input")
    code = files()
    net, identity = load(root / "results/iterative-v4-f2-s42/step-011394.pt", CHECKPOINT, WIDTH)
    check((identity["cycle"], identity["arm"], identity["step"], identity["seed"],
           identity["positions"]) == (4, "F2", 11394, 42, 7852516352), "incorrect snapshot")
    audit, free = {}, {}
    for label, (u, v) in (("repeat", (x, y)), ("clean", other)):
        audit[label] = {}
        for pair in ("AC", "BD"):
            audit[label][pair] = inspect(net, u, v, pair, label == "repeat")
            emit("compared", label, pair)
        free[label] = {k: generate(net, u, k) for k in "AD"}
        check(free[label]["A"] == free[label]["D"], "changed greedy decisions")
        emit("generated", label, "AD")
    audit_checks(audit, refs, comparison)
    check_free(free)
    events = []
    for i, order in enumerate(("ABCD", *ORDERS)):
        events.append([])
        for k in order:
            entry = trial(net, k, x, y)
            check(entry["observed"] == refs["D" if k in "BD" else "C"], "decision drift")
            events[-1].append(entry)
            emit("verified", i, k)
    d = dict(version="aligned-131k-v1", parent=PARENT, design=DESIGN,
             prior_shape=EVIDENCE, files=code, seed=42, checkpoint=CHECKPOINT,
             device="cpu", split="generated", step=11394, precision="BF16",
             batch=1, threads=1, python=sys.version.split()[0], torch=str(torch.__version__),
             numpy=np.__version__, cpu_capability=torch.backends.cpu.get_cpu_capability(),
             inputs=inputs, trials=events, free=free, audit=audit, report=summarize(events, refs))
    verify(d)
    return d


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(run(p.parse_args().root), allow_nan=False, sort_keys=True, indent=2))
