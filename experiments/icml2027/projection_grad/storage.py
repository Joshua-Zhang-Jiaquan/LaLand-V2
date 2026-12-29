"""CPU allocation events in one backward through a vocabulary view, excluding projection GEMMs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from architecture import vocabulary
from stream_cast.candidate import require
from .candidate import _CastAndPad


def digest(tensor):
    require(tensor.is_contiguous(), "expected contiguous matrix")
    return sha256(memoryview(tensor.detach().numpy()).cast("B")).hexdigest()


def measure(table, active, grad, *, padded):
    require(
        0 < active < table.size(0) and grad.shape == table[:active].shape, "wrong generated cut"
    )
    payload = table[:active].detach().bfloat16()
    count = Counter()
    if padded:
        out = _CastAndPad.apply(table.view_as(table), payload, count)
    else:
        out = vocabulary.view((table[:active], payload))
    require(out.data_ptr() == payload.data_ptr(), "extra forward buffer")
    with torch.autograd.profiler.profile(
        profile_memory=True, record_shapes=True, use_cuda=False
    ) as report:
        (g,) = torch.autograd.grad(out, table, grad)
    require(
        g.is_contiguous()
        and g.dtype == torch.float32
        and g.shape == table.shape
        and table.grad is None
        and count["backward"] == int(padded),
        "invalid derivative",
    )
    require(not int(g[active:].count_nonzero()), "padding gradient")
    for start in range(0, active, 1024):
        end = min(active, start + 1024)
        require(torch.equal(g[start:end], grad[start:end].float()), "value changed")
    amounts = Counter()
    for event in report.function_events:
        if event.self_cpu_memory_usage > 0:
            amounts[event.name] += event.self_cpu_memory_usage
    return dict(
        gradient_sha256=digest(g),
        returned_bytes=g.numel() * g.element_size(),
        positive_self_cpu_bytes=dict(amounts),
        positive_total_bytes=sum(amounts.values()),
    )


def compare(active, width, padding, *, reverse=False):
    """Measure the same generated derivative in opposite orders across independent invocations."""
    gen = torch.Generator().manual_seed(7129)
    table = torch.randn(
        (active + padding, width), generator=gen, dtype=torch.float32
    ).requires_grad_()
    grad = torch.randn((active, width), generator=gen, dtype=torch.bfloat16)
    grad[0, 0] = -0.0
    pairs = {}
    for name in ("candidate", "reference") if reverse else ("reference", "candidate"):
        pairs[name] = measure(table, active, grad, padded=name == "candidate")
    base, trial = pairs["reference"], pairs["candidate"]
    require(base["gradient_sha256"] == trial["gradient_sha256"], "gradient bytes differ")
    avoided = base["positive_total_bytes"] - trial["positive_total_bytes"]
    expected = 4 * active * width
    return dict(
        shape=[active + padding, width],
        active=active,
        expected_prefix_bytes=expected,
        difference_bytes=avoided,
        agrees_with_prefix_hypothesis=avoided == expected,
        **pairs,
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--width", type=int, choices=(256, 512), required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized(),
        "single-thread CPU required",
    )
    require(
        args.out.is_absolute() and not args.out.exists() and not args.out.is_symlink(),
        "use a fresh external file",
    )
    compare(23, 8, 4)
    result = dict(
        device="cpu",
        torch=str(torch.__version__),
        hardware_qualified=False,
        metric="sum of positive profiler self CPU allocation events during one backward",
        **compare(248070, args.width, 250, reverse=args.reverse),
    )
    with args.out.open("x") as fh:
        json.dump(result, fh, allow_nan=False, indent=2, sort_keys=True)
        fh.write("\n")
    print("Allocation difference in bytes", result["difference_bytes"])


if __name__ == "__main__":
    main()
