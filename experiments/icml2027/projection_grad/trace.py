"""Inspect nested eager ATen calls for one synthetic vocabulary edge on CPU."""

import json
import os
from collections import Counter

import torch
from architecture import vocabulary
from stream_cast.candidate import require
from stream_cast.replay import exact

from .candidate import _CastAndPad


def observe(padded):
    full = torch.arange(100, dtype=torch.float32).reshape(20, 5).requires_grad_()
    payload = full[:17].detach().bfloat16()
    upstream = (payload - 42).bfloat16()
    upstream[0, 0] = -0.0
    output = (
        _CastAndPad.apply(full.view_as(full), payload, Counter())
        if padded
        else vocabulary.view((full[:17], payload))
    )
    with torch.autograd.profiler.profile(record_shapes=True) as prof:
        (got,) = torch.autograd.grad(output, full, upstream)
    expected = torch.cat((upstream.float(), torch.zeros(3, 5)))
    exact(expected, got, "prefix and signed zeros")
    ops = Counter()
    names = ("aten::slice_backward", "aten::_to_copy", "aten::copy_", "aten::zero_")
    for event in prof.function_events:
        if event.input_shapes and event.name in names:
            ops[event.name, tuple(event.input_shapes[0])] += 1
    return {
        "slice_backward": ops["aten::slice_backward", (17, 5)],
        "active_cast": ops["aten::_to_copy", (17, 5)],
        "active_copies": ops["aten::copy_", (17, 5)],
        "full_zero": ops["aten::zero_", (20, 5)],
        "tail_zero": ops["aten::zero_", (3, 5)],
    }


def trace():
    reference = observe(False)
    trial = observe(True)
    baseline_ops = dict(slice_backward=1, active_cast=1, active_copies=2, full_zero=1, tail_zero=0)
    trial_ops = dict(slice_backward=0, active_cast=0, active_copies=1, full_zero=0, tail_zero=1)
    return dict(
        torch=str(torch.__version__),
        stream_cast=reference,
        projection_grad=trial,
        expected_eager_pattern=reference == baseline_ops and trial == trial_ops,
        hardware_qualified=False,
    )


if __name__ == "__main__":
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "" and torch.get_num_threads() == 1, "CPU only"
    )
    report = trace()
    print(json.dumps(report, sort_keys=True, indent=2))
    require(report["expected_eager_pattern"], "inspect actual lowering before assuming savings")
