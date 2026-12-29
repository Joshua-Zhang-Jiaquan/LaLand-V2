"""Candidate fused replay of native row log probabilities, outside production.

The Triton kernel has a CPU interpreter test. Native H100 verification is
deliberately separate from the software tests.
"""

import os
import torch
import triton
import triton.language as tl


@triton.jit
def _reconstruct(scores, maximum, anchor, out, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    index = row * cols + col
    active = col < cols
    value = tl.load(scores + index, active, 0.0).to(tl.float32)
    m = tl.load(maximum + row)
    a = tl.load(anchor + row)
    # Preserve the two subtractions in order. Combining the shifts can
    # change low bits of normalized scores at large vocabulary widths.
    tl.store(out + index, (value - m) + a, active)


def reconstruct(scores, maximum, anchor):
    if not (
        scores.ndim == 2
        and scores.is_contiguous()
        and scores.dtype == torch.bfloat16
        and 0 < scores.size(0) <= 1024
        and 0 < scores.size(1) <= 248320
        and all(
            t.shape == (len(scores),)
            and t.is_contiguous()
            and t.dtype == torch.float32
            and t.device == scores.device
            for t in (maximum, anchor)
        )
    ):
        raise ValueError("unsafe reconstruction shape")
    if not scores.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        raise ValueError("CPU reconstruction requires the Triton interpreter")
    result = torch.empty_like(scores, dtype=torch.float32)
    _reconstruct[(len(scores), triton.cdiv(scores.size(1), 1024))](
        scores,
        maximum,
        anchor,
        result,
        scores.size(1),
        BLOCK=1024,
        num_warps=4,
    )
    return result
