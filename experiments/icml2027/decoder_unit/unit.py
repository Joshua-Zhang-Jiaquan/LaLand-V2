"""Same shared-layout decoder in a real checkpoint and two independent captures."""

import torch
from torch.nn import functional as F

from architecture.network import stream_checkpoint
from decoder_graph.body import Cut, _addresses, _meta, fixture, shared, vjp
from stream_cast.candidate import require
from stream_cast.replay import exact

from .validate import WARMUPS


def sample(body, i):
    """A narrow view of the hidden gradient before the 32 alignment channels."""
    cut = fixture(body, i)
    padded = F.pad(cut.upstream, (0, 32))
    return cut._replace(upstream=padded[..., :-32])


def _args(values):
    x, state, keys, vals, cos, sin, *layout = values
    return x, (cos, sin), (state, keys, vals, shared.Layout(*layout))


def eager(body, cut):
    """Checkpoint the cut boundary, including the four differentiable inputs."""
    entries = 0

    def visit(*values):
        nonlocal entries
        entries += 1
        return body(*_args(values))

    leaves = tuple(t.detach().requires_grad_(True) for t in cut[:4])
    with torch.autocast(cut.x.device.type, dtype=torch.bfloat16, cache_enabled=False):
        hidden, mass = stream_checkpoint(visit, *leaves, *cut[4:-1])
    gradients = torch.autograd.grad(hidden, (*leaves, *body.parameters()), cut.upstream)
    require(entries == 2, "expected one initial forward and one checkpoint replay")
    return (hidden.detach(), mass.detach(), *gradients)


@torch.no_grad()
def _initial(body, cut):
    with torch.autocast(cut.x.device.type, dtype=torch.bfloat16, cache_enabled=False):
        return body(*_args(cut[:-1]))


def _buffer(t):
    return torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device).copy_(t)


class Replay:
    """Refresh both surfaces even when the caller provides the same cut for each."""

    def __init__(self, body, example):
        self.device = example.x.device
        self.body = body
        self.params = _addresses(body)
        self.spec = tuple(map(_meta, example))
        self._check(example)
        self.static = Cut(*map(_buffer, example))
        self._check(self.static)
        if example.x.is_cuda:
            self._capture()

    def _check(self, cut):
        d = self.device
        require(
            type(cut) is Cut and all(t.device == d and not t.requires_grad for t in cut)
            and tuple(map(_meta, cut)) == self.spec
            and cut.upstream.stride(-2) == cut.x.size(-1) + 32
            and self.params == _addresses(self.body) and self.body.training
            and torch.is_grad_enabled() and not torch.is_autocast_enabled(d.type),
            "changed parameters, metadata, mode or strides",
        )
        if d.type == "cuda":
            require(torch.cuda.current_device() == d.index
                    and torch.cuda.current_stream(d) == torch.cuda.default_stream(d),
                    "use the selected default stream for replay")

    def _capture(self):
        # Keep CUDA events, timers, allocator statistics and verification off this stream.
        d = self.device
        self.side = torch.cuda.Stream(device=d)
        self.side.wait_stream(torch.cuda.default_stream(d))
        self.fwd, self.derivative = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.stream(self.side):
            for _ in range(WARMUPS):
                _initial(self.body, self.static)
                vjp(self.body, self.static)
            self.side.synchronize()
            with torch.cuda.graph(self.fwd, stream=self.side):
                self.first = _initial(self.body, self.static)
            with torch.cuda.graph(self.derivative, stream=self.side):
                self.second = vjp(self.body, self.static)
        torch.cuda.default_stream(d).wait_stream(self.side)

    def __call__(self, cut, *, audit=False):
        self._check(cut)
        for dest, src in zip(self.static[:-1], cut[:-1], strict=True):
            dest.copy_(src)
        if cut.x.is_cuda:
            self.fwd.replay()
            first = self.first
        else:
            first = _initial(self.body, self.static)
        owned = tuple(v.clone() for v in first)
        # Model reconstruction of the decoder inputs by the surrounding segment.
        for dest, src in zip(self.static, cut, strict=True):
            dest.copy_(src)
        if cut.x.is_cuda:
            self.derivative.replay()
            second = self.second
        else:
            second = vjp(self.body, self.static)
        if audit:
            exact(owned, second[:2], "initial and rematerialized outputs")
        gradients = tuple(v.clone() for v in second[2:])
        result = (*owned, *gradients)
        if audit:
            ids = {t.untyped_storage().data_ptr() for t in result}
            private = (*first, *second, *cut, *self.static, *self.body.parameters())
            require(len(ids) == len(result)
                    and all(t.untyped_storage().data_ptr() not in ids for t in private),
                    "result aliases static storage, input, parameter or another result")
        return result
