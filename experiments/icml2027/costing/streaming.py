"""CPU-only experiments on checkpoint placement. This module is never imported by training."""

import argparse
import gc
import json
import math
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensor

from .probe import Case, GIB, RESEARCH, Retain, _sample, probe


def projected_forward(net, inputs, opts, mode, *, keep, chunk, limit):
    """Exercise production layer code under one of two unshipped replay policies.

    Whole runs one independent row with layer and CE checkpoints. Segment
    checkpoints only the outside of each segment, with no conditional
    allocation decisions or nested recovery in the replayed function.
    """
    x = inputs[0]
    if x.device.type != "cpu" or (not isinstance(x, FakeTensor) and x.numel() > 1024):
        raise ValueError("offline fake shapes or tiny CPU fixtures only")
    segment = opts["segment"]
    if mode not in ("whole", "segment") or opts["group"] * segment < x.size(1):
        raise ValueError("use a single outer group")
    if mode == "whole" and segment != x.size(1):
        raise ValueError("whole must have one segment")
    if mode == "segment" and (keep or limit):
        raise ValueError("segment replay must be independent of memory pressure")
    original = net._segment

    def inner(ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy):
        if policy is not None or ck != (mode == "segment"):
            raise ValueError("unexpected outer checkpoint settings")
        return original(
            ids,
            mask,
            t,
            weight,
            past,
            offset,
            mode == "whole",
            evidence,
            teacher,
            seeds,
            (keep, chunk, limit),
        )

    with patch.object(net, "_segment", inner):
        return net(*inputs, ck=(mode == "segment"), **opts)


def estimate(case, mode="current", *, keep=0, limit=0):
    if case.arm not in RESEARCH or not case.stream or not 0 <= keep <= 20 or not 0 <= limit <= 70:
        raise ValueError("bounded research stream required")
    details = {}

    def run(model, inputs, options, tr):
        cap = Retain(tr, limit) if mode == "whole" else limit
        out = projected_forward(
            model, inputs, options, mode, keep=keep, chunk=case.stream_ce, limit=cap
        )
        if mode == "whole":
            if len(tr.ce) != math.ceil(tr.active / case.stream_ce):
                raise RuntimeError("incomplete retention trace")
            details.update(
                before_ce_gib=round(tr.ce[0] / GIB, 3),
                retained_chunks=sum(x < limit * GIB for x in tr.ce),
                policy=[keep, case.stream_ce, limit],
            )
        return out

    if mode == "current":
        if keep or limit:
            raise ValueError("production stream has no conditional layer or CE retention")
        row = probe(case)
    else:
        row = _sample(case, run)
    row.update(details)
    row.update(
        mode=mode,
        original_default_ce_and_replay=(mode == "current" and case.stream_ce == 256),
        matrix_per_position=row["matrix_flops"] / row["positions"],
    )
    return row


def sweep():
    for size, n in (("200m", 16384), ("1b", 8192)):
        yield Case("evidence-copy", size, stream=(16384, 1, 1)), "current", 0, 0
        yield Case("evidence-copy", size, stream=(16384, 1, 1), stream_ce=1024), "current", 0, 0
        yield Case("evidence-copy", size, stream=(65536, 1, 1), stream_ce=1024), "current", 0, 0
        yield Case("evidence-copy", size, stream=(4096, 4, 4)), "current", 0, 0
        yield Case("evidence-copy", size, stream=(4096, 4, 2)), "current", 0, 0
        for length in [n, 4096] if size == "1b" else [n]:
            for pieces in (1, 2):
                yield Case(
                    "evidence-copy", size, stream=(length, pieces, pieces), stream_ce=1024
                ), "segment", 0, 0
        yield Case("evidence-copy", size, stream=(65536, 1, 1), stream_ce=1024), "whole", (
            12 if size == "200m" else 1
        ), (65 if size == "200m" else 60)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=("200m", "1b"))
    p.add_argument("--mode", choices=("current", "whole", "segment"))
    args = p.parse_args()
    torch.set_num_threads(1)
    for case, mode, keep, limit in sweep():
        if args.mode and mode != args.mode or args.size and case.size != args.size:
            continue
        result = estimate(case, mode, keep=keep, limit=limit)
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
