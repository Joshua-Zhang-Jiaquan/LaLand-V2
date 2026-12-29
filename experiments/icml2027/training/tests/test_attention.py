"""Compare grouped-query mask geometry with explicit CPU pair matrices."""

import pytest
import torch
import torch.nn.functional as F

from training.attention import attention_work
from training.execution import Trace, reduce_ops


@pytest.mark.parametrize("n,m", [(5, 5), (3, 11), (8, 5)])
@pytest.mark.parametrize("mask", ["rectangle", "upper_left", "lower_right"])
def test_gqa_shapes(n, m, mask):
    q = (2, 6, n, 8)
    k = (2, 2, m, 8)
    v = (2, 2, m, 16)
    active = torch.ones(n, m)
    if mask != "rectangle":
        active = active.tril(0 if mask == "upper_left" else m - n)
    pairs = int(active.sum()) * 12
    for backward, per_pair in ((False, 48), (True, 112)):
        count = attention_work(q, k, v, backward, mask)
        assert count[0] == pairs * per_pair
        assert count[4] == 12 * n * m * per_pair
        assert count[5] == count[4] - count[0]


@pytest.mark.parametrize("causal", [True, False])
def test_cpu_flash_dispatch(causal):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v = [torch.randn(2, 4, 6, 8, requires_grad=True) for _ in range(3)]
    trace = Trace(torch.device("cpu"))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        with trace.section("forward"):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        with trace.section("backward"):
            out.sum().backward()
    total = reduce_ops([dict(ops=trace.ops)])["total"]
    pairs = 8 * (21 if causal else 36)
    assert total["matrix_flops"] == pairs * 112
    assert total["fused_attention_rectangle_flops"] == 8 * 36 * 112
    assert total["fused_causal_savings_estimate"] == (8 * 36 - pairs) * 112


def test_raw_efficient_lower_right_uses_sequence_first_layout():
    from training.attention import fused_work

    b, h, n, m, d = 2, 6, 3, 7, 8
    q = torch.empty(b, n, h, d)
    k = torch.empty(b, m, 2, d)
    args = (q, k, k, None, None, None, None, None, 0.0, 2, True)
    work, mask, dtype = fused_work(
        torch.ops.aten._efficient_attention_forward.default,
        "_efficient_attention_forward",
        args,
        {},
    )
    assert mask == "lower_right" and dtype == "float32"
    assert work[0] == b * h * (5 + 6 + 7) * 4 * d
