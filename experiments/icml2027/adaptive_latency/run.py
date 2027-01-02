"""CPU-only request comparison. Seal progress outside each measured interval."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import which
import gc
import json
import os
import sys

import numpy as np
import torch

from first_latency import provenance
from first_latency.run import authenticated
from adaptive_greedy import Session
from dual_greedy import Projection
from dual_greedy.f2 import F2
from reader_cost import stamp
from restart_audit import check, digest, file_hash, read
from suffix_native.build import CXX
import short_index
import suffix_packed
from . import (ACCEPT, CASES, CLOCKS, PATHS, SIZE, blocks, identity, phases,
               public, summarize, valid, verify)


def request(net, path, x, y, library=None, exact_library=None):
    check(torch.is_inference_mode_enabled() and torch.is_autocast_enabled("cpu")
          and torch.get_autocast_dtype("cpu") == torch.bfloat16
          and not torch.is_autocast_cache_enabled(), "CPU BF16 without weight cache required")
    check(path in PATHS and len(x) == 16128 and len(y) == ACCEPT, "length or reader")
    prompt = x[-SIZE:] if path.endswith("4") else x
    adaptive = path.startswith("A")
    session = None
    outputs = []
    gc.collect()
    try:
        start = stamp()
        reader = F2(net)
        if adaptive:
            session = Session(reader, prompt, neural_start=len(prompt)-SIZE,
                              posterior_start=0, targets=256, library=library,
                              exact_library=exact_library)
        else:
            reader.prefill(prompt)
        ready = stamp()
        for i in range(ACCEPT):
            if adaptive:
                heads = session.predict()
                outputs.append(session.accept(y[i]))
            else:
                p = Projection(reader.emit(), reader.vocab, (), 0.)
                greedy = p.greedy("base")
                score = p.scores(y[i]).base
                reader.append(y[i])
                outputs.append((greedy, score))
            if i == 0:
                first = stamp()
        end = stamp()
        check(reader.position == (len(x) if path == "N16" else SIZE) + ACCEPT,
              "wrong neural work")
        if adaptive:
            check(outputs[-1].greedy == heads and
                  [(s.id, s.position) for s in outputs] ==
                  [(z, len(prompt)+i) for i,z in enumerate(y)], "wrong stream")
            initial = "repeat" if outputs[0].exact else "short" if outputs[0].short else "absent"
            native = [(s.greedy.native, s.nll.native) for s in outputs]
        else:
            initial, native = None, outputs
        clocks = {}
        for name, values in zip(CLOCKS, zip(start, ready, first, end, strict=True), strict=True):
            clocks[name] = [b-a for a,b in zip(values[:-1], values[1:], strict=True)]
            phases(clocks[name])
        return digest(outputs), digest(native), initial, clocks
    finally:
        if session is not None:
            session.close()


def controls(net, prompts, libs):
    out = {}
    for case in CASES:
        case_rows = {}
        for path in PATHS:
            full, native, initial, _ = request(net, path, *prompts[case], *libs)
            unpacked = None
            if path.startswith("A"):
                ref = request(net, path, *prompts[case])
                check((full, native, initial) == ref[:3] and
                      case_rows["N4"]["native"] == native and
                      initial == (case if path == "A16" else "absent"), "preflight parity")
                unpacked = ref[0]
            case_rows[path] = dict(native=native, full=full, unpacked=unpacked, initial=initial)
        out[case] = case_rows
        print(f"controls verified {case}", file=sys.stderr, flush=True)
    return out


def timing_row(net, case, path, prompts, ctrl, libs):
    full, native, mode, clocks = request(net, path, *prompts[case], *libs)
    ref = ctrl[case][path]
    check((full, native, mode) == (ref["full"],ref["native"],ref["initial"]),
          "control changed")
    return dict(path=path, signature=full, **clocks)


def store(path, value):
    with path.open("x", encoding="utf8") as f:
        print(json.dumps(value, sort_keys=True, allow_nan=False), file=f)


def capture(net, prompts, libs, private, header, resume):
    files = ["warm.json"] + [f"row-{i:02}.json" for i in range(48)]
    check(private.resolve() == private, "canonical directory required")
    if resume is None:
        private.mkdir(mode=0o700)
    check(private.is_dir() and not (private.stat().st_mode & 0o077), "private folder")
    count = sum(1 for _ in private.iterdir())
    check({x.name for x in private.iterdir()} == set(files[:count]), "unexpected residue")
    def pin(n):
        return digest([file_hash(private/p) for p in files[:n]])
    check((count == 0 and resume is None) or
          (count > 0 and valid(resume) and pin(count) == resume), "wrong resume receipt")
    ctrl = controls(net, prompts, libs)
    warm = dict(**header, controls=ctrl)
    if count:
        check(read(private/files[0]) == warm, "preflight changed")
    else:
        store(private/files[0], warm)
        print(f"0 verified receipt={pin(1)}", file=sys.stderr, flush=True)
    items = []
    j = 0
    for i, case, order in blocks():
        rows = []
        for path in order:
            j += 1
            dest = private/files[j]
            if j < count:
                line = read(dest)
            else:
                line = timing_row(net, case, path, prompts, ctrl, libs)
                store(dest, line)
                print(f"{j} verified receipt={pin(j+1)}", file=sys.stderr, flush=True)
            check(line["path"] == path and line["signature"] == ctrl[case][path]["full"],
                  "order or output changed")
            rows.append(line)
        items.append({"pass":i,"case":case,"runs":rows})
    return verify(dict(**warm, blocks=items, report=summarize(items)))


def collect(root, private, resume):
    check(torch.get_num_threads() == torch.get_num_interop_threads() == 1
          and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "one CPU thread required")
    spec = identity()
    net = authenticated(root, provenance())
    prompts = {case:public(case) for case in CASES}
    with TemporaryDirectory() as tmp, short_index.built(parent=tmp) as short:
        packed = suffix_packed.binding(tmp)
        exact = suffix_packed.Library(packed)
        postings, = Path(tmp).glob("short-*/postings.so")
        env = dict(torch=str(torch.__version__), numpy=str(np.__version__),
                   compiler=file_hash(Path(which(CXX[0])).resolve()),
                   exact_library=file_hash(packed), short_library=file_hash(postings))
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            return capture(net, prompts, (short, exact), private,
                           dict(identity=spec, runtime=env), resume)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--resume")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(collect(args.root, args.private, args.resume), sort_keys=True, indent=2,
                     allow_nan=False))
