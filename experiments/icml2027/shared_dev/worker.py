"""CPU BF16, one route per process and an authenticated cursor after each unit."""

import argparse
import os
from pathlib import Path
import time

import torch

from analysis_dev.conditional_cpu import load_cpu
from chain_dev.mix import Frozen
from data import check, read
from evaluation import linked

from . import protocol as p


def independent(model, docs, n, record):
    """A second full native call on the first pair of documents per domain."""
    from architecture import mass_audit
    from suffix_profile.capture import observe
    import numpy as np

    seq = torch.as_tensor(docs[:, -n:].astype("int64"))
    mass = []
    with mass_audit.sample(mass):
        _, trace, ids = observe(model, seq, "native", 256)
    del ids
    inactive = trace["ce"].reshape(2, 8, 32)[:, :, 4:].astype("float64").sum(axis=(1, 2))
    check(np.isfinite(inactive).all(), "nonfinite reference scores")
    for i, total in enumerate(inactive):
        check(
            abs(float(total) - record[i]["inactive_nll"]) <= 1e-7,
            "independent inactive-slot comparison failed",
        )
    return dict(native_inactive=inactive.tolist(), mass=mass_audit.summary(mass))


def score(label, inputs, model, reader, route):
    import shared_reader as impl

    if label == "linked":
        info, tokens, annotations = inputs
        d = linked.LANGUAGES.index(info["domain"])
        seed = 210000 + d * 10000 + info["id"] * 100
        return impl.document(model, reader, tokens, annotations, info["task"], seed, route=route)
    if label == "single":
        return impl.single(model, reader, *inputs, route=route)
    check(label == "text", "unregistered operation")
    docs, _, _ = inputs
    return {str(n): impl.language(model, reader, docs, n, route=route) for n in p.SIZES}


def evaluate(root, out, checkpoint, selector, kind, route, expected, resume=None):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU process only")
    source = p.identity(kind, route)
    check(p.digest(source) == expected, "wrong approved source")
    rows = p.payload(out, source, resume=resume)
    seconds = read(out / "progress.json")["seconds"] if resume else 0.0
    start = time.monotonic()
    reader = Frozen(selector)
    model = load_cpu(checkpoint, root)
    pin = resume
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for index, (label, inputs) in enumerate(p.inputs(root, kind)):
            ident = p.key(label, inputs)
            if index < len(rows):
                check(
                    rows[index]["key"] == ident and rows[index]["label"] == label,
                    "resumed item identity changed",
                )
                continue
            check(index == len(rows), "skipped work")
            result = score(label, inputs, model, reader, route)
            if route == "native" and label == "text" and inputs[2] == 0:
                result["independent"] = {
                    str(n): independent(model, inputs[0], n, result[str(n)]) for n in p.SIZES
                }
            rows.append(dict(key=ident, label=label, result=result))
            pin = p.persist(out, source, rows, seconds + time.monotonic() - start)
            print("sealed unit", len(rows), p.COUNTS[kind], pin, flush=True)
    check(source == p.identity(kind, route), "implementation drift")
    final = p.finish(out, source, pin)
    p.open_packet(out, source, final)
    print("complete", final, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=p.KINDS, required=True)
    parser.add_argument("--route", choices=p.ROUTES, required=True)
    parser.add_argument("--show-source", action="store_true")
    for k in ("data", "out", "checkpoint", "selector"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--expected")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.show_source:
        print(p.digest(p.identity(args.kind, args.route)))
        return
    check(
        all((args.data, args.out, args.checkpoint, args.selector, args.expected)),
        "missing run inputs",
    )
    evaluate(
        args.data,
        args.out,
        args.checkpoint,
        args.selector,
        args.kind,
        args.route,
        args.expected,
        args.resume,
    )


if __name__ == "__main__":
    main()
