"""Run the predeclared timings separately from the dense FP64 audits."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from dataclasses import astuple, replace
from pathlib import Path
import gc
import json
import math
import sys
import numpy as np
import torch
from donor_65.run import load
from read_incremental import Session as Incremental
from read_time_131 import Session as Original, fixture, verify_fixture, WIDTH
from read_time_131.run import meter
from reader_cost import stamp, durations
from suffix_cache.oracle import _scan
from .audit import clean, compare
from . import (
    prior,
    check,
    digest,
    source,
    summarize,
    check_unit,
    verify,
    CONFIG,
    ORDERS,
    CHECKPOINT,
    PREFIX,
    ACCEPT,
    VIEWS,
    CACHED,
    DESIGN,
    OLD,
)


@contextmanager
def body_work(net, enabled):
    calls = Counter()
    hooks = []

    def record(i):
        def call(module, inputs, output):
            calls[i] += inputs[0].size(-2)

        return call

    try:
        if enabled:
            for i, layer in enumerate(net.body):
                hooks.append(layer.qkv.register_forward_hook(record(i)))
        yield calls
    finally:
        for hook in hooks:
            hook.remove()


def audit_scratch(kv, meter):
    """Measure the actual per-block allocations outside the timed region."""
    tensors = [t for pair in kv for t in pair]
    storage = [t.untyped_storage() for t in tensors]
    check(
        len(kv) == 28
        and all(len(pair) == 2 for pair in kv)
        and len({s.data_ptr() for s in storage}) == 56
        and all(
            t.dtype == torch.bfloat16
            and t.device.type == "cpu"
            and t.shape == (1, 1, 2, 79, 64)
            and t.is_contiguous()
            and s.nbytes() == 20224
            for t, s in zip(tensors, storage, strict=True)
        )
        and sum(s.nbytes() for s in storage) == meter["block_kv_bytes"] == 1132544,
        "invalid BF16 scratch allocation",
    )


def tap(session, x, y, raw, inspector):
    """Inspect the actual emitted vectors. Never call the predictor twice."""
    content = np.array(x + y, dtype=np.int64)
    before = session.reader.emit

    def observe():
        pos = session.index.position
        posts = session.index.lookup()
        check(posts == _scan(content[:pos]), "changed posting")
        e = before()
        if inspector is not None and pos % 32 == 0:
            inspector(session.reader.base.net._scratch, session.meter)
        raw.append((replace(e, logits=e.logits.copy()), posts))
        return e

    session.reader.emit = observe


def run_one(net, key, x, y, *, trace=False, repeat=True):
    cached = key in CACHED
    width, n = CONFIG[VIEWS[key]]
    gc.collect()
    raw = []
    with meter(net) as count, body_work(net, trace) as work:
        start = stamp()
        s = (Incremental if cached else Original)(net, x, VIEWS[key])
        ready = stamp()
        pre = count.copy()
        if trace:
            work.clear()
            tap(s, x, y, raw, audit_scratch if cached else None)
        it = s.teacher_forced(y)
        first = next(it)
        prediction = stamp()
        rest = list(it)
        done = stamp()
    cpu, wall = [durations(t) for t in zip(start, ready, prediction, done, strict=True)]
    rows = [first, *rest]
    check(
        count["reader"] - pre["reader"] == 2
        and pre["query"] == n * pre["reader"]
        and count["query"] == n * count["reader"],
        "query count",
    )
    check(
        s.reader.base.position == width + ACCEPT
        and s.index.position == PREFIX + ACCEPT
        and s.reader.base.read is None
        and s.count == ACCEPT
        and [r.id for r in rows] == y
        and [r.position for r in rows] == list(range(PREFIX, PREFIX + ACCEPT))
        and all(bool(r.lexical) == repeat for r in rows),
        "wrong cursor or context",
    )
    counts = (
        dict(s.meter)
        if cached
        else dict(
            neural_prefix=width,
            lexical_prefix=PREFIX,
            queries_per_block=n,
            layers=len(net.body),
            blocks=2,
            commits=2,
            accepted=64,
            body_positions_per_layer=2048,
            pointer_positions=2048,
            vocab_positions=64,
            block_kv_bytes=0,
            block_kv_peak_bytes=0,
        )
    )
    witness = dict(
        observed=dict(
            signature=digest([astuple(t) for t in rows]),
            active=sum(t.lexical for t in rows),
            posterior_nll=math.fsum(t.nll.posterior for t in rows) / ACCEPT,
            prefix=width,
            lexical=PREFIX,
            accepted=ACCEPT,
            prefill_queries=pre["query"],
            decode_queries=count["query"] - pre["query"],
        ),
        work=counts,
    )
    if trace:
        check(
            len(raw) == len(rows)
            and work
            == dict.fromkeys(range(len(net.body)), counts["body_positions_per_layer"]),
            "cache or layer count",
        )
        return witness, [(e, r, p) for r, (e, p) in zip(rows, raw, strict=True)]
    return witness, dict(cpu=cpu, wall=wall, path=key, witness=digest(witness))


def emit(*s):
    print(*s, file=sys.stderr, flush=True)


def collect(root):
    check(
        torch.get_num_threads() == 1 and not torch.is_grad_enabled(), "wrong CPU mode"
    )
    reference = prior()
    x, y = fixture()
    a, b = clean()
    data = dict(repeat=verify_fixture(x, y), clean=digest([a, b]))
    files = source()
    with torch.inference_mode(False), torch.autocast("cpu", enabled=False):
        net, ident = load(
            root / "results/iterative-v4-f2-s42/step-011394.pt", CHECKPOINT, WIDTH
        )
    check(
        (ident["cycle"], ident["arm"], ident["step"], ident["seed"], ident["positions"])
        == (4, "F2", 11394, 42, 7852516352)
        and not net.training,
        "wrong model",
    )
    seen = {}
    events = []
    for i, order in enumerate(("ABCD", *ORDERS)):
        group = []
        for k in order:
            spec, row = run_one(net, k, x, y)
            if i == 0:
                check_unit(k, spec, reference)
                seen[k] = spec
            else:
                check(spec == seen[k], "signature or work changed")
                group.append(row)
            emit("verified", i, k)
        if i:
            events.append(group)
    report = summarize(seen, events, reference)
    audit = {}
    for label, xx, yy in (("repeat", x, y), ("clean", a, b)):
        audit[label] = {}
        for pair in ("AB", "CD"):
            logs = []
            for k in pair:
                sig, raw = run_one(net, k, xx, yy, trace=True, repeat=label == "repeat")
                check(
                    sig["work"] == seen[k]["work"]
                    and (label != "repeat" or sig == seen[k]),
                    "audited execution drift",
                )
                logs.append(raw)
            audit[label][pair] = compare(*logs)
            del logs, raw
            emit("compared", label, pair)
    result = dict(
        version="incremental-time-v1",
        parent=OLD,
        files=files,
        design=DESIGN,
        device="cpu",
        split="generated",
        step=11394,
        seed=42,
        threads=1,
        batch=1,
        checkpoint=CHECKPOINT,
        precision="BF16",
        numpy=np.__version__,
        torch=str(torch.__version__),
        python=sys.version.split()[0],
        cpu_capability=torch.backends.cpu.get_cpu_capability(),
        input_commitments=data,
        observed=seen,
        events=events,
        numerics=audit,
        report=report,
    )
    verify(result)
    return result


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        print(
            json.dumps(
                collect(p.parse_args().root), sort_keys=True, indent=2, allow_nan=False
            )
        )
