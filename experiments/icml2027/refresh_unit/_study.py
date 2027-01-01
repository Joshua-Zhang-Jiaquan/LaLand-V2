"""Exclusive decoder measurement. All numerical evidence uses generated tensors."""

from itertools import chain
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from decoder_graph.body import Cut, shared
from decoder_graph.check import rng
from decoder_graph.measure import _memory, _reset
from decoder_refresh import Engine as Refresh
from decoder_replay import Engine as Graph
from decoder_unit.check import _bytes
from decoder_unit.measure import _policy
from decoder_unit.unit import _args
from state_device import Candidate
from stream_cast.candidate import require
from stream_cast.replay import exact

from .validate import (
    CHECKS, CPU, DESIGN, GPU, LIMIT_SECONDS, VERSION, orders, summary, validate,
)


def _guard(end):
    require(perf_counter_ns() < end, "decoder measurement exceeded the internal time guard")


def _cut(net, generator, offset):
    """Independent historical tensors with the actual absolute position of this cut."""
    req, c = net._candidate, net.cfg
    n, h, d = req.segment // 32, c.kv_heads, c.dh

    def draw(*shape):
        return torch.randn(*shape, generator=generator, device="cpu")

    x = draw(1, n, 32, c.d_model)
    cos, sin = net.rotation(x, offset)
    pages = offset // 16 + 2 * torch.arange(n)
    valid = (torch.arange(3)[None, :] < pages[:, None]).repeat_interleave(16, -1)[None]
    layout = shared.layout(c, valid, pages[None, :] * 16 - valid.sum(-1))
    state = draw(1, n, h, 2 * d, d + 1) * 0.05
    state[..., -1] = 1.0
    state *= layout.present
    mask = valid[:, :, None, :, None]
    keys, values = [(draw(1, n, h, 48, d) * mask).bfloat16() for _ in range(2)]
    cut = Cut(x, state, keys, values, cos, sin, *layout, draw(*x.shape) * 0.125)
    staged = Cut(*(t.to(req.device).contiguous() for t in cut))
    return staged._replace(upstream=F.pad(staged.upstream, (0, 32))[..., :-32])


def _prepare(device):
    tiny = device.type == "cpu"
    req = Candidate(arm="D2", size="tiny" if tiny else "200m", width=256 if tiny else 131072,
                    mode="cpu_mirror" if tiny else "cuda_bf16", device=device)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        net = req.make()
    g = torch.Generator(device="cpu").manual_seed(42)
    starts = range(0, req.width, req.segment)
    rows = tuple(tuple(_cut(net, g, i) for i in starts) for _ in range(2))
    return net, rows


def _addresses(items):
    return {t.untyped_storage().data_ptr() for t in items}


def _stamp(items):
    return tuple((id(t), t.data_ptr(), t._version) for t in items)


class _Audit:
    """Compare one returned cut at a time. Do not save rows of parameter gradients."""

    def __init__(self, net, engines, rows, deadline):
        self.deadline = deadline
        self.compared = self.gradients = self.output_bytes = 0
        self.masters = (*net.body.parameters(), *net.final.parameters())
        self.private = _addresses(self.masters)
        self.private.update(_addresses(chain.from_iterable(chain.from_iterable(rows))))
        self.private.update(_addresses(engines[1]._payloads))
        for engine in engines:
            require(all(a is b for a, b in zip(self.masters, engine.parameters, strict=True)),
                    "engines must expose the same student leaves in order")
            r = engine._replay
            self.private.update(_addresses(r.static))
            if r.device.type == "cuda":
                self.private.update(_addresses((*r.first, *r.second)))

    def owned(self, items):
        ptrs = _addresses(items)
        require(len(ptrs) == len(items) and self.private.isdisjoint(ptrs)
                and all(not t.requires_grad and t.grad_fn is None for t in items),
                "aliased or differentiable output")

    def compare(self, cut, forward, derivatives):
        _guard(self.deadline)
        (hidden, mass), _ = forward
        require(hidden.shape == cut.x.shape and hidden.dtype == mass.dtype == torch.float32
                and mass.numel() == 1, "wrong decoder outputs")
        require(all(g.shape == x.shape and g.dtype == x.dtype
                    for g, x in zip(derivatives[0], (*cut[:4], *self.masters), strict=True)),
                "wrong derivative order, dimensions or precision")
        self.owned((*forward[0], *forward[1], *derivatives[0], *derivatives[1]))
        exact(forward[0], forward[1], "hidden and mass")
        exact(derivatives[0], derivatives[1], "input and parameter derivatives")
        size = _bytes((*forward[0], *derivatives[0]))
        require(self.output_bytes in (0, size), "changed output size")
        self.output_bytes = size
        self.compared += 1
        self.gradients += len(derivatives[0])


def _row(engines, row, audit=None):
    """Single path when timed. Interleave two paths only for exact comparison."""
    for engine in engines:
        engine.check()
    saved = []
    with torch.no_grad(), torch.autocast(row[0].x.device.type, dtype=torch.bfloat16,
                                         cache_enabled=False):
        for cut in row:
            args = _args(cut[:-1])
            saved.append(tuple(e.initial(*args) for e in engines))
    if audit is not None:
        audit.owned(tuple(t for segment in saved for pair in segment for t in pair))
    witness = None
    with torch.no_grad():
        for cut in reversed(row):
            args = _args(cut[:-1])
            forward = saved.pop()
            grads = tuple(e.backward(*args, cut.upstream) for e in engines)
            if audit is not None:
                audit.compare(cut, forward, grads)
                if not saved:
                    witness = forward[0][0].clone(), grads[0][0].clone()
            del grads, forward
    for engine in engines:
        engine.check()
    if audit is not None:
        for src, payload in zip(engines[1]._sources, engines[1]._payloads, strict=True):
            exact(payload, src.detach().bfloat16(), "stale projection")
    return witness


def _qualify(net, engines, rows, deadline):
    audit = _Audit(net, engines, rows, deadline)
    original = tuple(p.detach().clone() for p in audit.masters)
    weight = net.body[0].qkv.weight
    slot = next(i for i, t in enumerate(audit.masters) if t is weight)
    before = _row(engines, rows[0], audit)
    other = _row(engines, rows[1], audit)
    require(all(not torch.equal(x, y) for x, y in zip(before, other, strict=True)),
            "stale hidden state or input gradient across rows")
    with torch.no_grad():
        weight.neg_()
    try:
        changed = _row(engines, rows[0], audit)
        require(all(not torch.equal(x, y) for x, y in zip(before, changed, strict=True)),
                "master change did not reach the hidden state and input gradient")
    finally:
        with torch.no_grad():
            weight.copy_(original[slot])
    exact(_row(engines, rows[0], audit), before, "restored first cut")
    exact(audit.masters, original, "decoder masters after restoration")
    # Regenerate one cut at a time to check actual bytes without a second full
    # pair of staged rows. Timed windows get only boundary version checks.
    generator = torch.Generator(device="cpu").manual_seed(42)
    for row in rows:
        for i, cut in enumerate(row):
            _guard(deadline)
            exact(cut, _cut(net, generator, i * net._candidate.segment), "staged input changed")
    return audit


def _setup(device, setup, name, factory, deadline):
    _guard(deadline)
    if setup is None:
        return factory()
    _reset(device)
    start = perf_counter_ns()
    result = factory()
    torch.cuda.synchronize(device)
    setup[name] = dict(wall_ms=(perf_counter_ns() - start) / 1e6, **_memory(device))
    return result


def _window(device, engine, row, deadline):
    _guard(deadline)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    _reset(device)
    origin = perf_counter_ns()
    start.record()
    _row((engine,), row)
    end.record()
    end.synchronize()
    wall = (perf_counter_ns() - origin) / 1e6
    return dict(wall_ms=wall, event_ms=start.elapsed_time(end), **_memory(device))


def run(device, rank):
    deadline = perf_counter_ns() + LIMIT_SECONDS * 10**9
    schedule = orders(rank)
    flags = _policy(device)
    cuda = flags is not None
    require((not cuda or device.index == rank) and not torch.distributed.is_initialized(),
            "use one independent process on the specified rank")
    before = rng(device)
    setup = {} if cuda else None
    net, rows = _setup(device, setup, "common", lambda: _prepare(device), deadline)
    graph = _setup(device, setup, "graph", lambda: Graph(net), deadline)
    refresh = _setup(device, setup, "refresh", lambda: Refresh(net), deadline)
    engines = dict(graph=graph, refresh=refresh)
    if cuda:
        _reset(device)
    inputs = tuple(chain.from_iterable(chain.from_iterable(rows)))
    versions = _stamp(inputs)
    audit = _qualify(net, (graph, refresh), rows, deadline)
    req = net._candidate
    cut = rows[0][0]
    require(all(_bytes(c) == _bytes(cut) and c.upstream.stride() == cut.upstream.stride()
                for row in rows for c in row), "inconsistent staged cuts")
    shape = dict(width=req.width, segment=req.segment, segments=len(rows[0]),
                 layers=len(net.body), parameters=sum(t.numel() for t in graph.parameters),
                 parameter_tensors=len(graph.parameters), projection_tensors=len(refresh._payloads),
                 payload_bytes=_bytes(refresh._payloads), input_bytes=_bytes(cut),
                 owned_output_bytes=audit.output_bytes, upstream_pitch=cut.upstream.stride(-2))
    masters = _stamp(graph.parameters)

    def check():
        _guard(deadline)
        require(_stamp(inputs) == versions and _stamp(graph.parameters) == masters
                and all(t.grad is None for t in net.parameters()) and _policy(device) == flags
                and not torch.distributed.is_initialized(), "changed inputs, weights or policy")
        exact(rng(device), before, "changed RNG")

    check()
    pairs = []
    verification = None
    if cuda:
        for row, order in zip(rows, schedule[:2], strict=True):
            for name in order:
                _guard(deadline)
                _row((engines[name],), row)
        torch.cuda.synchronize(device)
        check()
        verification = _memory(device)
        for i, order in enumerate(schedule):
            pair = dict(order=list(order), row=i % 2)
            for name in order:
                pair[name] = _window(device, engines[name], rows[i % 2], deadline)
            pairs.append(pair)
        check()
    checks = dict(CHECKS, compared_segments=audit.compared, compared_gradients=audit.gradients,
                  warmup_rows=len(rows) if cuda else 0, measured_rows=len(pairs),
                  counts=refresh.counts())
    return validate(dict(version=VERSION, design=DESIGN, rank=rank, seed=42,
                         mode=GPU if cuda else CPU, shape=shape, cuda_policy=flags,
                         checks=checks, setup=setup, verification_memory=verification,
                         paired=pairs, summary=summary(pairs) if cuda else None), rank)
