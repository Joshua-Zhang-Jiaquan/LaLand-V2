"""A single fixed-shape decoder call and its explicit first-order derivatives."""

from typing import NamedTuple

import torch
from torch import nn

from decoder_layout import model as shared
from state_loop import model
from stream_cast.candidate import require


class Cut(NamedTuple):
    # Only the first four arguments receive gradients.
    x: torch.Tensor
    state: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    log_ratio: torch.Tensor
    present: torch.Tensor
    blocked: torch.Tensor
    upstream: torch.Tensor


class Body(nn.Module):
    """Original flat 20 + 8 layers, or the 2 + 2 tiny CPU mirror, and final RMS."""

    def __init__(self, size):
        super().__init__()
        require(
            size in ("tiny", "200m")
            and torch.get_default_device().type == "cpu"
            and torch.get_default_dtype() == torch.float32,
            "expected a fixed CPU FP32 initialization",
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            net = model.make("D2", size)
        self.cfg = net.cfg
        self.body = net.body
        self.final = net.final
        self.width = 64 if size == "tiny" else 4096
        require(
            len(self.body) == (4 if size == "tiny" else 28)
            and self.cfg.supervision == "none"
            and self.cfg.decoder == "ar"
            and not self.cfg.hierarchy
            and all(
                p.requires_grad and p.dtype == torch.float32 for p in self.parameters()
            ),
            "unexpected fixed-condition decoder",
        )

    def forward(self, x, rot, bank):
        for layer in self.body:
            x, _, mass = shared.causal_layer(layer, x, rot, bank)
        return self.final(x), mass


def fixture(body, case):
    """Build on CPU using a private generator. Include missing and distant history."""
    require(type(case) is int and case in (0, 1), "expected generated case 0 or 1")
    c = body.cfg
    device = next(body.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(42 + case)
    n = body.width // 32
    h, d = c.kv_heads, c.dh

    def fresh(*shape):
        return torch.randn(*shape, generator=g, device="cpu")

    x = fresh(1, n, 32, c.d_model)
    offset = 0 if case == 0 else min(131072, c.max_seq) - body.width
    cos, sin = shared.block.LaLaLanD.rotation(body, x, offset)
    pages = offset // 16 + 2 * torch.arange(n)
    valid = (torch.arange(3)[None, :] < pages[:, None]).repeat_interleave(16, -1)[None]
    bg = pages[None, :] * 16 - valid.sum(-1)
    layout = shared.layout(c, valid, bg)
    state = fresh(1, n, h, 2 * d, d + 1) * 0.05
    state[..., -1] = 1.0
    state *= layout.present
    mask = valid[:, :, None, :, None]
    keys, values = [(fresh(1, n, h, 48, d) * mask).bfloat16() for _ in range(2)]
    upstream = fresh(*x.shape) * 0.125
    cut = Cut(x, state, keys, values, cos, sin, *layout, upstream)
    return Cut(*(t.to(device).contiguous() for t in cut))


def vjp(body, cut):
    """Output, last mass, d(x,state,keys,values), then gradients in parameter order."""
    leaves = tuple(t.detach().requires_grad_(True) for t in cut[:4])
    x, state, keys, values = leaves
    bank = (state, keys, values, shared.Layout(*cut[6:9]))
    with torch.autocast(x.device.type, dtype=torch.bfloat16, cache_enabled=False):
        out, mass = body(x, (cut.cos, cut.sin), bank)
    grads = torch.autograd.grad(
        out,
        (*leaves, *body.parameters()),
        grad_outputs=cut.upstream,
        allow_unused=False,
        retain_graph=False,
        create_graph=False,
    )
    return (out.detach(), mass.detach(), *grads)


def _meta(t):
    return (t.shape, t.stride(), t.dtype, t.device, t.requires_grad)


def _addresses(body):
    # AdamW and load_state_dict may change values in place, never tensor addresses.
    return tuple((id(p), p.data_ptr(), _meta(p)) for p in body.parameters())


class Replay:
    """One exclusive process and stream. Return independent tensors on every call."""

    def __init__(self, body, example):
        require(
            type(body) is Body
            and type(example) is Cut
            and all(t.is_contiguous() and not t.requires_grad for t in example)
            and example.x.device == next(body.parameters()).device
            and all(t.device == example.x.device for t in example),
            "expected a generated contiguous cut on the decoder device",
        )
        self.body = body
        self.params = _addresses(body)
        self.static = Cut(*(t.clone() for t in example))
        self.signature = tuple(map(_meta, self.static))
        self.device = example.x.device
        self.graph = None
        self._check(example)
        if self.device.type == "cpu":
            # Same copy lifetime as the graph path. All numerical work remains eager.
            self.output = tuple(v.clone() for v in vjp(body, self.static))
        else:
            self.stream = torch.cuda.current_stream(self.device)
            require(
                self.stream != torch.cuda.default_stream(self.device),
                "capture requires a dedicated stream",
            )
            for _ in range(3):
                vjp(body, self.static)
            self.stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.output = vjp(body, self.static)

    def _check(self, cut):
        require(
            type(cut) is Cut
            and tuple(map(_meta, cut)) == self.signature
            and self.body.training
            and torch.is_grad_enabled()
            and not torch.is_autocast_enabled(self.device.type)
            and _addresses(self.body) == self.params,
            "changed cut, parameter storage or execution context",
        )
        if self.graph is not None:
            require(
                torch.cuda.current_device() == self.device.index
                and torch.cuda.current_stream(self.device) == self.stream,
                "wrong CUDA device or stream",
            )

    def __call__(self, cut):
        self._check(cut)
        for dest, src in zip(self.static, cut, strict=True):
            dest.copy_(src)
        if self.graph is None:
            for dest, src in zip(self.output, vjp(self.body, self.static), strict=True):
                dest.copy_(src)
        else:
            self.graph.replay()
        # Graph-owned output storage is overwritten by the very next replay.
        return tuple(t.clone() for t in self.output)
