"""Twenty fresh requests with one frozen CPU F2, including four untimed warmups."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from dataclasses import astuple
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from donor_65.run import load
from reader_cost import stamp, durations
from . import (
    PREFIX,
    WIDTH,
    ACCEPT,
    CONFIG,
    ORDERS,
    DESIGN,
    BOUNDARY,
    CHECKPOINT,
    FILES,
    HERE,
    check,
    digest,
    file_hash,
    fixture,
    summarize,
    verify_fixture,
    validate,
    verify_record,
    Session,
)


@contextmanager
def meter(net):
    counts = Counter(reader=0, query=0)
    handles = []

    def hook(name):
        def record(*args):
            counts[name] += 1

        return record

    try:
        for key, module in (("reader", net.refiner), ("query", net.refiner.query)):
            handles.append(module.register_forward_hook(hook(key)))
        yield counts
    finally:
        for handle in handles:
            handle.remove()


def trial(net, key, x, y):
    width, n = CONFIG[key]
    gc.collect()
    with meter(net) as count:
        start = stamp()
        session = Session(net, x, key)
        ready = stamp()
        pre = count.copy()
        iterator = session.teacher_forced(y)
        first = next(iterator)
        generated = stamp()
        rest = list(iterator)
        end = stamp()
    check(
        count["reader"] - pre["reader"] == 2
        and pre["query"] == n * pre["reader"]
        and count["query"] == n * count["reader"],
        "unexpected reader calls",
    )
    cpu, wall = [durations(t) for t in zip(start, ready, generated, end, strict=True)]
    rows = [first] + rest
    check(
        session.reader.base.position == width + ACCEPT
        and session.index.position == PREFIX + ACCEPT
        and [r.id for r in rows] == y
        and [r.position for r in rows] == list(range(PREFIX, PREFIX + ACCEPT))
        and all(r.lexical for r in rows),
        "unaligned forced IDs or invisible lexical match",
    )
    return (
        dict(
            signature=digest([astuple(t) for t in rows]),
            active=sum(t.lexical for t in rows),
            posterior_nll=math.fsum(t.nll.posterior for t in rows) / ACCEPT,
            prefix=width,
            lexical=PREFIX,
            accepted=ACCEPT,
            prefill_queries=pre["query"],
            decode_queries=count["query"] - pre["query"],
        ),
        dict(cpu=cpu, wall=wall),
    )


def collect(root):
    validate()
    check(torch.get_num_threads() == 1, "use one CPU thread")
    x, y = fixture()
    pin = verify_fixture(x, y)
    net, ident = load(
        root / "results/iterative-v4-f2-s42/step-011394.pt", CHECKPOINT, WIDTH
    )
    check(
        (ident["cycle"], ident["arm"], ident["step"], ident["positions"], ident["seed"])
        == (4, "F2", 11394, 7852516352, 42)
        and ident["checkpoint"] == CHECKPOINT
        and not net.training,
        "wrong cycle-four model",
    )
    observed = {}
    rows = []
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for i, order in enumerate(("ABCD", *ORDERS)):
            row = []
            for key in order:
                sig, c = trial(net, key, x, y)
                if i == 0:
                    observed[key] = sig
                else:
                    check(observed[key] == sig, "repeated measurement drift")
                    row.append(dict(key=key, signature=sig["signature"], **c))
                print("verified", i, key, file=sys.stderr, flush=True)
            if i:
                rows.append(row)
    out = dict(
        version="read-time-131-v1",
        checkpoint=CHECKPOINT,
        boundary=BOUNDARY,
        device="cpu",
        split="synthetic",
        batch=1,
        threads=1,
        seed=42,
        step=11394,
        fixture=pin,
        design=DESIGN,
        code=[file_hash(HERE / p) for p in ("__init__.py", "run.py")],
        sources=FILES,
        numpy=np.__version__,
        torch=str(torch.__version__),
        python=sys.version.split()[0],
        cpu_capability=torch.backends.cpu.get_cpu_capability(),
        observed=observed,
        measured=rows,
        report=summarize(observed, rows),
    )
    verify_record(out)
    return out


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            collect(p.parse_args().root), sort_keys=True, indent=2, allow_nan=False
        )
    )
