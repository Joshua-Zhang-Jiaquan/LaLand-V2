"""Validate the dense traces, then collect 20 independent paced CPU requests."""

from argparse import ArgumentParser
from dataclasses import astuple
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from donor_65.run import load
from incremental_time.audit import clean
from read_time_131 import fixture, verify_fixture, WIDTH
from . import CHECKPOINT, PARENT, SPEC, baseline, check, check_audit, digest, files, verify
from .stats import ORDERS, summarize
from .trial import trial


def trace(rows):
    h = sha256()
    check(len(rows) == 64, "raw length")
    for e, step, posts in rows:
        a = e.logits
        check(a.ndim == 1 and np.isfinite(a).all(), "invalid logits")
        h.update(repr((a.shape, a.dtype.str, e.ids, e.valid, e.pointer, e.log_keep,
                       e.log_copy, astuple(step), posts)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def emit(*s):
    print(*s, file=sys.stderr, flush=True)


def inspect(net, x, y, pair, repeat):
    counts, traces = {}, {}
    common = None
    for k in pair:
        r, counts[k], rows = trial(net, k, x, y, inspect=True, repeat=repeat)
        traces[k] = trace(rows)
        if common is None:
            common = r["observed"]
        check(r["observed"] == common and traces[k] == traces[pair[0]],
              "prepared decoder failed dense comparison")
        del rows
    return dict(counts=counts, traces=traces, common=common)


def run(root):
    check(torch.get_num_threads() == 1, "unexpected thread count")
    reference, inputs = baseline()
    x, y = fixture()
    other = clean()
    check(dict(repeat=verify_fixture(x, y), clean=digest(other)) == inputs,
          "changed generated request")
    scripts = files()
    net, identity = load(
        root / "results/iterative-v4-f2-s42/step-011394.pt", CHECKPOINT, WIDTH
    )
    check((identity["cycle"], identity["arm"], identity["step"], identity["seed"],
           identity["positions"]) == (4, "F2", 11394, 42, 7852516352), "wrong checkpoint")
    audit = {}
    for label, (u, v) in (("repeat", (x, y)), ("clean", other)):
        audit[label] = {}
        for pair in ("AC", "BD"):
            audit[label][pair] = inspect(net, u, v, pair, label == "repeat")
            emit("compared", label, pair)
    check_audit(audit, reference)
    events = []
    for i, ordering in enumerate(("ABCD", *ORDERS)):
        events.append([])
        for k in ordering:
            row = trial(net, k, x, y)
            check(row["observed"] == reference["D" if k in "BD" else "C"],
                  "incorrect forced decisions")
            events[-1].append(row)
            emit("verified", i, k)
    result = dict(version="prepared-131k-v1", parent=PARENT, design=SPEC, files=scripts,
                  device="cpu", split="generated", step=11394, seed=42, precision="BF16",
                  threads=1, batch=1, checkpoint=CHECKPOINT, python=sys.version.split()[0],
                  numpy=np.__version__, torch=str(torch.__version__),
                  cpu_capability=torch.backends.cpu.get_cpu_capability(),
                  inputs=inputs, trials=events, audit=audit, report=summarize(events, reference))
    verify(result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(run(parser.parse_args().root), indent=2, sort_keys=True, allow_nan=False))
