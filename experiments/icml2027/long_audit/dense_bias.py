"""Reproduce the lower-right bias construction conflict on affected torch versions.

Only this diagnostic process is affected by the temporary factory replacement.
The factory runs under ordinary dispatch again immediately after construction.
"""

import json
from unittest.mock import patch

import torch
from torch.nn.attention.bias import causal_lower_right
from torch.utils._python_dispatch import _disable_current_modes

from controls import attention
from training.execution import Trace


def bias_only(m, n):
    # The lazy mask constructor dispatches no attention or matrix product.
    with _disable_current_modes():
        return causal_lower_right(m, n)


def probe():
    trace = Trace(torch.device("cpu"))
    status = "native_ok"
    try:
        with trace.section("forward"):
            attention.causal_lower_right(32, 64)
    except RuntimeError as exc:
        if "Tensor subclass CausalBias" not in str(exc):
            raise
        status = "native_subclass_conflict"
    torch.manual_seed(301)
    q = torch.randn((1, 4, 32, 8), requires_grad=True)
    k, v = (torch.randn((1, 2, 64, 8), requires_grad=True) for _ in range(2))
    ref = attention.sdpa(q, k, v)
    gradients = torch.autograd.grad(ref.sum(), (q, k, v))
    trace = Trace(torch.device("cpu"))
    with patch.object(attention, "causal_lower_right", bias_only):
        with trace.section("forward"):
            observed = attention.sdpa(q, k, v)
        with trace.section("backward"):
            grads = torch.autograd.grad(observed.sum(), (q, k, v))
    torch.testing.assert_close((ref, gradients), (observed, grads), rtol=0, atol=0)
    counts = {
        name: sum(row["matrix_flops"] for row in trace.ops[name].values())
        for name in ("forward", "backward")
    }
    return dict(torch=torch.__version__, native=status, exact=True, counts=counts)


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
