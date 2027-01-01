"""Isolated, generated 16-tile segment. Never import a launcher or form a process group."""

from collections import Counter
from copy import deepcopy
from time import perf_counter_ns
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from architecture.network import stream_checkpoint
from state_device.vocabulary import current
from state_loop.model import preset
from stream_cast.candidate import _Stream, identity
from stream_cast.replay import exact

from .validate import ARMS, PAIRS, WARMUP, combine, protocol, require, verify
from .workspace import Scratch, _Loss, distinct, tile


def _policy(device):
    require(
        type(device) is torch.device and device.type in ("cpu", "cuda")
        and torch.get_num_threads() == 1
        and torch.get_default_dtype() == torch.float32
        and torch.get_default_device() == torch.device("cpu")
        and torch.is_grad_enabled() and not torch.is_autocast_enabled(device.type),
        "expected an explicit device, one thread and ordinary FP32 defaults",
    )
    if device == torch.device("cpu"):
        return "cpu-mirror"
    require(device.type == "cuda" and device.index is not None, "use an indexed H100")
    current(device)
    require(
        "H100" in torch.cuda.get_device_name(device)
        and torch.cuda.get_device_capability(device) == (9, 0)
        and torch.cuda.is_bf16_supported(including_emulation=False)
        and not torch.cuda.is_current_stream_capturing(),
        "expected an initialized H100 with no graph capture",
    )
    from stable_device.settings import flags

    return flags(torch)


class Head(_Stream, nn.Module):
    """Only the two FP32 master matrices used by the real streamed head."""

    def __init__(self, device, seed=42):
        super().__init__()
        self.device = device
        self._candidate = SimpleNamespace(device=device)
        self._in_row = False
        self.witness = Counter()
        c = self.cfg = preset("D2", "tiny" if device.type == "cpu" else "200m")
        dims = protocol("cpu" if device.type == "cpu" else "h100")["dimensions"]
        require(
            dims == dict(hidden=c.d_model, alignment=2 * c.page_size, embed=c.embed_width,
                         vocab=c.text_vocab, padded=c.vocab_size)
            and c.ce_chunk == 256 and c.alignment and c.tied,
            "student geometry changed",
        )
        g = torch.Generator(device=device).manual_seed(seed)

        def matrix(rows):
            m = nn.Module()
            data = torch.randn(rows, c.embed_width, generator=g, device=device)
            m.weight = nn.Parameter(data.mul_(0.02))
            return m

        self.table = matrix(c.vocab_size)
        self.projection = matrix(c.d_model)

    def sample(self, n, seed):
        c, d = self.cfg, self.device
        g = torch.Generator(device=d).manual_seed(seed)
        h = torch.randn(n, c.d_model + 32, generator=g, device=d)
        y = torch.randint(c.text_vocab, (n,), generator=g, device=d)
        y[::32] = 7
        if n:
            y[-1] = c.text_vocab - 1
        # A fixed synthetic alternative supplies the gradient of the copy mixture.
        gate = torch.randn(n, generator=g, device=d) - 2
        match = torch.full_like(gate, -1e30)
        match[::16] = F.logsigmoid(gate[::16]) - 3.5
        side = torch.tensor([0, 1, 1, c.mask_id], device=d)
        return h, y, F.logsigmoid(-gate), match, side


class Clock:
    def __init__(self, device):
        self.d = device
        self.events = []
        if device.type == "cuda":
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            torch.cuda.synchronize(device)
        self.start = perf_counter_ns()
        if self.events:
            self.events[0].record()

    def split(self):
        self.middle = perf_counter_ns()
        if self.events:
            self.events[1].record()

    def end(self):
        if self.events:
            self.events[2].record()
            torch.cuda.synchronize(self.d)
        stop = perf_counter_ns()
        fwd, bwd = self.middle - self.start, stop - self.middle
        if self.events:
            a, b, c = self.events
            fwd, bwd = round(a.elapsed_time(b) * 1e6), round(b.elapsed_time(c) * 1e6)
        require(min(fwd, bwd, stop - self.start) > 0, "invalid segment duration")
        return dict(forward_ns=fwd, backward_ns=bwd, wall_ns=stop - self.start)


def segment(head, sample, mode):
    """Execute one non-reentrant replay and every projection VJP in native order."""
    h, y, keep, match, side = sample
    n, d = len(y), head.device
    require(n in (0, 64, 256, 4096) and mode in ARMS and not head._in_row, "bad case")
    require(
        y.shape == (n,) and y.dtype == torch.long and y.is_contiguous()
        and all(x.device == d for x in sample)
        and h.shape == (n, head.cfg.d_model + 32) and h.dtype == torch.float32
        and keep.shape == match.shape == (n,) and keep.dtype == match.dtype == torch.float32
        and bool(((y >= 0) & (y < head.cfg.text_vocab)).all()),
        "expected generated valid targets and matching features",
    )
    current(d)
    head.zero_grad(set_to_none=True)
    head.witness.clear()
    h = h.detach().requires_grad_(True)
    params = list(head.parameters())
    inputs = (*sample, *params)
    versions = tuple(map(identity, inputs))
    distinct(*inputs)
    clock = Clock(d)
    room = Scratch(d, head.cfg.text_vocab) if mode == "scratch" else None

    def body(x, targets):
        pieces = zip(x.split(256), targets.split(256), strict=True)
        return torch.cat([tile(head, a, b, room) for a, b in pieces])

    head._in_row = True
    try:
        with head.one_row() as counts:
            lease = head._lease
            lease.entered = True
            with torch.autocast(d.type, dtype=torch.bfloat16, cache_enabled=False):
                ce = stream_checkpoint(body, h, y)
                cost = -torch.logaddexp(keep - ce, match)
                coefficient = 0.05 / 256 if n == 64 else 0.95 / (12 * 131072)
                value = cost.sum() * coefficient * 8
                if n < 4096:
                    # Exercise the tied leaf and padding even on a zero-label cut.
                    value = value + F.embedding(side, head.table.weight).sum() * 1e-4
            lease.forward_done = True
            lease.ce_hook = ce.register_hook(lease.observe_loss)
            clock.split()
            value.backward()
    finally:
        head._in_row = False
    times = clock.end()
    tiles = max(1, n // 256)
    active = tiles if n else 0
    require(
        head._lease is None and counts.forward == counts.replay == tiles
        and counts.casts == counts.backward == 1 and counts.projections == 2 * n
        and head.witness == Counter(
            backward=active, empty=tiles - active, empty_replay=tiles - active
        )
        and tuple(map(identity, inputs)) == versions,
        "wrong projection counts, replay or changed input",
    )
    observed = (ce.detach(), value.detach(), h.grad, *(p.grad for p in params))
    require(
        all(x is not None and x.dtype == torch.float32 and not x.requires_grad for x in observed)
        and not h.grad[:, -32:].count_nonzero().item(),
        "missing, live or misrouted gradients",
    )
    distinct(*inputs, *observed, *((room.stage, room.sparse) if room is not None else ()))
    if room is not None:
        room.finish(2 * active, active)
    return observed, times


def signed(head, n):
    """Compare the actual BF16 boundary with non-contiguous signed cotangents."""
    x, y, *_ = head.sample(n, 80 + n)
    d = head.device
    with torch.no_grad(), torch.autocast(d.type, dtype=torch.bfloat16, cache_enabled=False):
        z = F.linear(
            F.linear(x[:, :-32], head.projection.weight.T),
            head.table.weight[: head.cfg.text_vocab],
        )
    require(z.dtype == torch.bfloat16, "wrong logit precision")
    z.requires_grad_(True)
    seeds = torch.tensor([1.0, -0.3, 0.0, -0.0, 2**-16, -2**-23, 0.1, 3.25], device=d)
    dy = seeds.repeat_interleave(2).repeat(n // 8)[::2]
    room = Scratch(d, head.cfg.text_vocab)
    stamp = tuple(map(identity, (z, y, dy)))
    native = F.cross_entropy(z.float(), y, reduction="none")
    other = _Loss.apply(z, y, room) if n else F.cross_entropy(z.float(), y, reduction="none")
    a = torch.autograd.grad(native, z, dy)[0]
    b = torch.autograd.grad(other, z, dy)[0]
    distinct(z, y, dy, room.stage, room.sparse, a, b, native, other)
    exact((native, a), (other, b), "signed CE or BF16 VJP")
    require(tuple(map(identity, (z, y, dy))) == stamp, "mutated signed inputs")
    room.finish(int(n > 0), int(n > 0))


def _adam(net):
    return torch.optim.AdamW(
        net.parameters(), lr=0.0003, betas=(0.9, 0.95),
        weight_decay=0.1, fused=net.device.type == "cuda",
    )


def probes(device):
    nets = [Head(device), Head(device)]
    opts = list(map(_adam, nets))
    edges, cuts = [], []
    for n in (0, 64, 256):
        signed(nets[0], n)
        edges.append(n)
        sample = nets[0].sample(n, 1200 + n)
        a, b = [segment(net, sample, mode)[0] for net, mode in zip(nets, ARMS, strict=True)]
        exact(a, b, "checkpointed head edge")
        del a, b
        cuts.append(n)
        if not n:
            continue
        norms = [
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            for m in nets
        ]
        exact(*norms, "clipping norm")
        for opt in opts:
            opt.step()
        exact(*(m.state_dict() for m in nets), "AdamW weights")
        exact(*(o.state_dict() for o in opts), "AdamW moments")
        if n == 64:
            # Only the scratch arm restarts. No tensor may be shared with the prior state.
            new = Head(device, seed=151)
            new.load_state_dict(nets[1].state_dict(), strict=True)
            resumed = _adam(new)
            resumed.load_state_dict(deepcopy(opts[1].state_dict()))
            distinct(*new.parameters(), *nets[1].parameters())
            exact(new.state_dict(), nets[0].state_dict(), "restored weights")
            exact(resumed.state_dict(), opts[0].state_dict(), "restored moments")
            nets[1], opts[1] = new, resumed
    steps = int(opts[1].state[nets[1].table.weight]["step"].item())
    return dict(signed_targets=edges, checkpoint_targets=cuts, adam_steps=steps, restored_after=1)


def _pair(head, first, seed, repeat):
    sample = head.sample(4096, seed)
    times, views = {}, {}
    for mode in (ARMS if first == "native" else ARMS[::-1]):
        views[mode], times[mode] = segment(head, sample, mode)
    exact(views["native"], views["scratch"], "matched ordinary segment")
    distinct(*views["native"], *views["scratch"])
    if repeat:
        other, _ = segment(head, sample, "native")
        exact(views["native"], other, "native self replay")
    gap = times["native"]["wall_ns"] - times["scratch"]["wall_ns"]
    return dict(times, faster=int(gap > 0), slower=int(gap < 0), tied=int(gap == 0))


def _memory(d):
    if d.type == "cpu":
        return None
    torch.cuda.synchronize(d)
    state = torch.cuda.memory_stats(d)
    free, total = torch.cuda.mem_get_info(d)
    peak = state["reserved_bytes.all.peak"]
    live = state["reserved_bytes.all.current"]
    return dict(
        allocated=state["allocated_bytes.all.peak"], active=state["active_bytes.all.peak"],
        reserved=peak, current=live, used=total - free, capacity=total,
        board=peak + max(0, total - free - live),
    )


def measure(device):
    policy = _policy(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    checks = probes(device)
    head = Head(device)
    observed = {name: [] for name in ARMS}
    for i in range(WARMUP + PAIRS):
        first = ARMS[i % 2]
        row = _pair(head, first, 8192 + i, repeat=i == 0)
        if i >= WARMUP:
            observed[first].append(row)
    require(_policy(device) == policy, "precision policy changed")
    groups = {name: combine(rows) for name, rows in observed.items()}
    checks.update(
        repeated_segment=True, exact_pairs=i + 1, finite=True, owned=True,
        unchanged=True, scratch_clear=True,
    )
    return verify(dict(
        protocol=protocol("cpu" if device.type == "cpu" else "h100"),
        checks=checks, orders=groups, all=combine(list(groups.values())), memory=_memory(device),
    ))
