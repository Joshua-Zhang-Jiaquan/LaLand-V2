"""Check analytic terms against dispatch on tiny CPU models only."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from architecture import archive, memory


def size(t):
    return t.numel() * t.element_size()


class Observe(TorchDispatchMode):
    """Collect tensor payloads at logical operator boundaries, including padded lanes."""

    def __init__(self, m):
        super().__init__()
        self.weights = {p.untyped_storage().data_ptr(): key for key, p in m.named_parameters()}
        self.converted = Counter()
        self.counts = Counter()
        self.in_partition = False
        self.in_append = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if (
            func in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype)
            and out.dtype == torch.bfloat16
            and args[0].dtype == torch.float32
        ):
            x = args[0]
            key = self.weights.get(x.untyped_storage().data_ptr())
            if key:
                self.converted[(key, tuple(x.shape))] += x.numel()
                self.counts["weight_cast_values"] += x.numel()
                if key == "table.weight":
                    self.counts["table_casts"] += 1
        if self.in_partition and func in (
            torch.ops.aten.matmul.default,
            torch.ops.aten.bmm.default,
        ):
            self.counts["correction_macs"] += out.numel() * args[0].shape[-1]
        if self.in_append and func == torch.ops.aten.cat.default:
            self.counts["archive_merge_bytes"] += size(out)
        if (
            func == torch.ops.aten.clone.default
            and out.dtype == torch.int32
            and tuple(out.shape[1:]) == (524288, 3)
        ):
            self.counts["lexical_clone_bytes"] += size(out)
        return out

    @contextmanager
    def record(self):
        partition = memory.partition
        append = archive.Pages.append
        gather = archive.gather

        def corrected(*args, **kw):
            self.counts["plan_calls"] += 1
            self.in_partition = True
            try:
                return partition(*args, **kw)
            finally:
                self.in_partition = False

        def merge(*args, **kw):
            self.in_append = True
            try:
                return append(*args, **kw)
            finally:
                self.in_append = False

        def fetch(*args, **kw):
            out = gather(*args, **kw)
            self.counts["chunk_gather_bytes"] += size(out)
            return out

        with (
            self,
            patch.object(memory, "partition", corrected),
            patch.object(archive.Pages, "append", staticmethod(merge)),
            patch.object(archive, "gather", fetch),
        ):
            yield self


class Backward(TorchDispatchMode):
    """Separate logical outputs of the CPU index gradient. No device traffic estimates."""

    def __init__(self):
        super().__init__()
        self.zeros = self.scatter = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if torch.is_tensor(out) and out.ndim == 5 and out.dtype == torch.bfloat16:
            if func == torch.ops.aten.new_zeros.default:
                self.zeros += size(out)
            if func == torch.ops.aten.index_put.default:
                self.scatter += size(out)
        return out


def synthetic_derivatives(width=1024, segment=128, prior=0, pattern="empty", checkpoint=False):
    """Independent original K/V read trace, two BF16 banks with eight features for CPU."""
    from architecture.network import stream_checkpoint

    if pattern not in ("empty", "repeat", "mixed"):
        raise ValueError("unknown pattern")
    g = torch.Generator(device="cpu").manual_seed(517)
    batch, heads, dim = 1, 2, 8
    inputs = []
    outputs = []

    def sample(n):
        leaves = [
            torch.randn(
                batch,
                n // 16,
                heads,
                16,
                dim,
                dtype=torch.bfloat16,
                generator=g,
                requires_grad=True,
            )
            for _ in range(2)
        ]
        inputs.extend(leaves)
        return leaves

    def piece(a, b, k, v, ids):
        a = archive.Pages.append(a, k)
        b = archive.Pages.append(b, v)
        return a, b, a.fetch(ids), b.fetch(ids)

    a, b = tuple(archive.Pages((x,)) for x in sample(prior)) if prior else (None, None)
    for start in range(prior, width, segment):
        recent = torch.arange(start // 16, (start + segment) // 16, 2)[None, :, None] - 1
        choices = (torch.rand(batch, segment // 32, 2, generator=g) * recent.clamp_min(1)).long()
        if pattern == "repeat":
            choices.zero_()
        ids = torch.cat((recent, choices.masked_fill(recent <= 0, -1)), -1)
        if pattern == "empty":
            ids.fill_(-1)
        fn = stream_checkpoint if checkpoint else lambda func, *args: func(*args)
        a, b, rk, rv = fn(piece, a, b, *sample(segment), ids)
        outputs.extend((rk, rv))
    upstream = [torch.ones_like(x) for x in outputs]
    with Backward() as counter:
        grad = torch.autograd.grad(outputs, inputs, grad_outputs=upstream)
    return dict(
        original_backward_zero_bytes=counter.zeros,
        cpu_index_put_bytes=counter.scatter,
        output_bytes=sum(map(size, outputs)),
        input_gradient_bytes=sum(map(size, grad)),
    )
