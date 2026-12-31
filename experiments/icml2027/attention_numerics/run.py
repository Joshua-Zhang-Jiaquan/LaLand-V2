"""Recompute the full and incremental references without using any observed input IDs."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import torch

from confirmation_training.binding import bind
from donor_65.run import load
from fixed_attention import Session, KeyWidth, QueryRows
from fixed_attention.trace import first_change, trace
from incremental_time.audit import clean, compare
from incremental_time import run as timing
from read_incremental import Session as Incremental
from read_time_131 import fixture, verify_fixture, WIDTH
from . import CHECKPOINT, DESIGN, REFERENCE, check, controls, digest, sources, validate


def path(net, x, y, cls, repeat, execute=timing.run_one):
    with ExitStack() as ctx:
        observations = []
        def observe(request, x, y, raw, inspector):
            timing.tap(request, x, y, raw, inspector)
            observations.append(ctx.enter_context(trace(net, request)))

        native = cls is None
        f = bind(execute, tap=observe, Incremental=cls or Incremental)
        mark, raw = f(net, "C" if native else "D", x, y, trace=True, repeat=repeat)
    check(len(observations) == 1 and len(observations[0]) == 64, "incomplete body")
    return mark, raw, observations[0]


def assess(net, x, y, repeat, reference=None, execute=timing.run_one):
    org, raw, left = path(net, x, y, None, repeat, execute)
    if repeat and reference:
        check(org == reference["C"], "incorrect full decoder")
    outputs = {}
    for name, cls in (("incremental", Incremental), ("keys", KeyWidth),
                      ("queries", QueryRows), ("both", Session)):
        mark, measurements, right = path(net, x, y, cls, repeat, execute)
        if reference:
            check(mark["work"] == reference["D"]["work"], "wrong cache")
            if repeat and name == "incremental":
                check(mark == reference["D"], "incorrect incremental reference")
        first = Counter(first_change(a, b) or "equal" for a, b in zip(left, right, strict=True))
        outputs[name] = dict(first=dict(first), scores=compare(raw, measurements),
                             calls=mark["work"], intact=digest(left), candidate=digest(right))
        del measurements, right
        if reference:
            print("verified", "repeat" if repeat else "clean", name, file=sys.stderr, flush=True)
    return outputs


def collect(root):
    check(torch.get_num_threads() == 1, "unsupported threads")
    ref = controls()
    x, y = fixture()
    other = clean()
    inputs = dict(repeat=verify_fixture(x, y), clean=digest(other))
    check(inputs == ref["input_commitments"], "unexpected fixture")
    files = sources()
    net, row = load(root / "results/iterative-v4-f2-s42/step-011394.pt", CHECKPOINT, WIDTH)
    check((row["cycle"], row["arm"], row["seed"], row["step"], row["positions"])
          == (4, "F2", 42, 11394, 7852516352), "checkpoint mismatch")
    data = {}
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for key, (u, v) in (("repeat", (x, y)), ("clean", other)):
            data[key] = assess(net, u, v, key == "repeat", ref["observed"])
            check(digest(data[key]["incremental"]["scores"]) ==
                  digest(ref["numerics"][key]["CD"]), "prior record not reproduced")
    result = dict(version="decoder-shapes-v1", parent=REFERENCE, design=DESIGN, files=files,
                  inputs=inputs, device="cpu", split="generated", threads=1, precision="BF16",
                  seed=42, step=11394, checkpoint=CHECKPOINT, torch=str(torch.__version__),
                  measurements=data)
    validate(result)
    return result


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(collect(p.parse_args().root), allow_nan=False, sort_keys=True, indent=2))
