"""Paired first-order edges for a single generated 1B workload."""

from collections import Counter
from weakref import ref

import torch
from architecture import vocabulary
from data import check
from projection_grad import candidate
from stream_cast import candidate as cast
from stream_update import state
from torch.nn import functional as F

ACTIVE, FULL, WIDTH = 248070, 248320, 512
TABLE_BYTES = 4 * FULL * WIDTH
MODES = ("cast", "padded")


class _Edge(torch.autograd.Function):
    """Count one derivative per edge in both arms. Reuse the exact two backward functions."""

    @staticmethod
    def forward(ctx, source, payload, counts, padded):
        check(
            source.is_cuda
            and source.device == payload.device
            and source.dtype == torch.float32
            and source.requires_grad
            and source.is_contiguous()
            and source.shape == (FULL if padded else ACTIVE, WIDTH)
            and payload.dtype == torch.bfloat16
            and not payload.requires_grad
            and payload.is_contiguous()
            and payload.shape == (ACTIVE, WIDTH),
            "expected the detached 1B prefix on the master device",
        )
        ctx.padded = padded
        ctx.witness = counts
        if padded:
            ctx.shape = source.shape
            return payload
        return vocabulary._CastView.forward(ctx, source, payload)

    @staticmethod
    def backward(ctx, grad):
        check(
            not torch.is_grad_enabled()
            and grad.dtype == torch.bfloat16
            and grad.shape == (ACTIVE, WIDTH),
            "invalid vocabulary derivative",
        )
        if ctx.padded:
            dx, _, _ = candidate._CastAndPad.backward(ctx, grad)
        else:
            ctx.witness["backward"] += 1
            dx, _ = vocabulary._CastView.backward(ctx, grad)
        return dx, None, None, None


def edge(source, payload, counts, mode):
    check(mode in MODES, "unknown projection")
    return _Edge.apply(source, payload, counts, mode == "padded")


class Student(cast.Research):
    """Keep the original row lease, DDP call and both projection GEMMs."""

    def __init__(self, cfg, mode):
        super().__init__(cfg)
        check(mode in MODES, "invalid trial")
        self.mode = mode
        self.witness = Counter()

    def _ce(self, h, y, cache=None):
        check(self._lease is not None and cache is None, "requires a streamed row")
        source, payload = self._lease.projection(self, h)
        if self.mode == "padded":
            source = self.table.weight.view_as(self.table.weight)
        reduced = F.linear(h, self.projection.weight.T)
        table = edge(source, payload, self.witness, self.mode)
        return F.cross_entropy(F.linear(reduced, table).float(), y, reduction="none")


def probe(device, refs):
    """One direct derivative of each kind before constructing a trainer. No timed kernels."""
    check(device.type == "cuda", "CUDA prerequisite")
    gen = torch.Generator(device=device).manual_seed(7129)
    full = torch.randn(
        (FULL, WIDTH), device=device, dtype=torch.float32, generator=gen, requires_grad=True
    )
    payload = full[:ACTIVE].detach().bfloat16()
    grad = torch.randn(payload.shape, device=device, dtype=torch.bfloat16, generator=gen)
    grad[0, 0] = -0.0
    refs.extend(ref(x) for x in (full, payload, grad))
    result = {}
    for mode in MODES:
        counts = Counter()
        source = full[:ACTIVE] if mode == "cast" else full.view_as(full)
        output = edge(source, payload, counts, mode)
        check(output.data_ptr() == payload.data_ptr(), "extra forward buffer")
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        (g,) = torch.autograd.grad(output, full, grad)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        free, total = torch.cuda.mem_get_info(device)
        board = reserved + max(0, total - free - torch.cuda.memory_reserved(device))
        check(
            g.is_contiguous()
            and g.shape == full.shape
            and g.dtype == torch.float32
            and full.grad is None
            and counts["backward"] == 1
            and not int(g[ACTIVE:].count_nonzero())
            and torch.signbit(g[0, 0]).item(),
            "invalid full gradient",
        )
        for a, b in zip(g[:ACTIVE].split(4096), grad.split(4096), strict=True):
            check(torch.equal(a, b.float()), "probe gradient changed")
        result[mode] = dict(
            gradient=state.fingerprint({"gradient": g}),
            before=before,
            peak=peak,
            reserved=reserved,
            board=board,
        )
        refs.extend(ref(x) for x in (output, source, g))
        del a, b, output, source, g
    return result
