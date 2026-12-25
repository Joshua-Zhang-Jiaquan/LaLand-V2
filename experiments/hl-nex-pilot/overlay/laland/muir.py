"""Static Muir (paper Eq. 8). All state matrices are [batch, head, key, value]."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .telemetry import active


def linear(i, o):
    return nn.Linear(i, o, bias=False)


def norm(d):
    return nn.RMSNorm(d, eps=1e-6)


def interactions(left, k, log_decay, tile=32):
    """Causal (L_i * exp(c_i-c_j)) @ k_j. Never exponentiate a positive lag.

    Pivot at the start of each row tile for earlier columns. Only the diagonal
    tiles need pairwise per-channel differences. Upper triangle is discarded.
    """
    parts = []
    for i in range(0, k.size(-2), tile):
        sl = slice(i, i + tile)
        c = log_decay[..., sl, :]
        pivot = c[..., :1, :]
        a = left[..., sl, :]
        diag = (c.unsqueeze(-2) - c.unsqueeze(-3)).clamp_max(0).exp()
        block = (a.unsqueeze(-2) * diag * k[..., None, sl, :]).sum(-1)
        if i:
            prev = k[..., :i, :] * (pivot - log_decay[..., :i, :]).exp()
            off = (a * (c - pivot).exp()) @ prev.transpose(-1, -2)
            block = torch.cat((off, block), -1)
        parts.append(F.pad(block, (0, k.size(-2) - block.size(-1))))
    return torch.cat(parts, -2)


def scan(q, k, value, log_alpha, erase, state, chunk):
    """Solve for all rank-one write residuals within a chunk in parallel."""
    ys = []
    for start in range(0, k.size(-2), chunk):
        sl = slice(start, start + chunk)
        key, query, v, log_a, b = (x[..., sl, :] for x in (k, q, value, log_alpha, erase))
        if key.size(-2) == 1:
            h = log_a.exp().transpose(-1, -2) * state
            state = h + key.transpose(-1, -2) @ (v - (b * key) @ h)
            ys.append(query @ state)
            continue
        c = log_a.cumsum(-2)
        old = c.exp()
        erase_key = b * key
        lower = interactions(erase_key, key, c).tril(-1)
        rhs = v - (erase_key * old) @ state
        delta = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
        scores = interactions(query, key, c).tril()
        ys.append((query * old) @ state + scores @ delta)
        final = c[..., -1:, :]
        state = (
            final.exp().transpose(-1, -2) * state
            + (key * (final - c).exp()).transpose(-1, -2) @ delta
        )
    return torch.cat(ys, -2), state


def grouped_scan(q, k, value, log_alpha, erase, state, chunk, group, tile=32):
    """Batch the state-independent work. Carry the exact FP32 state in order."""
    length = k.size(-2)
    if group <= 1 or length < 2 * chunk:
        return scan(q, k, value, log_alpha, erase, state, chunk)
    outputs = []
    stop = length - length % chunk
    inputs = (q, k, value, log_alpha, erase)
    for first in range(0, stop, chunk * group):
        end = min(first + chunk * group, stop)
        n = (end - first) // chunk
        query, key, v, log_a, b = (
            x[..., first:end, :].unflatten(-2, (n, chunk)) for x in inputs
        )
        c = log_a.cumsum(-2)
        old = c.exp()
        erase_key = b * key
        lower = interactions(erase_key, key, c, tile).tril(-1)
        scores = interactions(query, key, c, tile).tril()
        last = c[..., -1:, :]
        decay = last.exp().transpose(-1, -2)
        write = (key * (last - c).exp()).transpose(-1, -2)
        tensors = (lower, scores, erase_key * old, query * old, v, decay, write)
        for lo, score, e, u, val, forget, w in zip(*(x.unbind(-3) for x in tensors)):
            rhs = val - e @ state
            delta = torch.linalg.solve_triangular(lo, rhs, upper=False, unitriangular=True)
            outputs.append(u @ state + score @ delta)
            state = forget * state + w @ delta
    if stop < length:
        tail, state = scan(*(x[..., stop:, :] for x in inputs), state, chunk)
        outputs.append(tail)
    return torch.cat(outputs, -2), state


def depthwise(conv, raw):
    """Avoid launching one scalar CPU convolution per channel on short streams."""
    if raw.device.type != "cpu":
        return conv(raw)
    windows = raw.unfold(-1, conv.kernel_size[0], 1)
    return (windows * conv.weight.to(raw.dtype)).sum(-1)


class Muir(nn.Module):
    def __init__(self, spec, chunk=256):
        super().__init__()
        d = spec["width"]
        f = spec["ffn_width"]
        self.heads = spec["heads"]
        self.dim = spec["head_dim"]
        self.chunk = chunk
        self.scan_group = 1
        self.scan_tile = 32
        self.ranks = [spec["gate_ranks"][g] for g in "fbgw"]
        self.pre = norm(d)
        self.qkv = linear(d, d * 3)
        self.conv = nn.Conv1d(3 * d, 3 * d, spec["conv_kernel"], groups=3 * d, bias=False)
        self.down = linear(d, sum(self.ranks))
        self.up = nn.ModuleList(nn.Linear(r, d) for r in self.ranks)
        self.gamma = nn.Parameter(torch.ones(d))
        self.a_log = nn.Parameter(torch.empty(self.heads))
        self.head_norm = norm(d)
        self.out = linear(d, d)
        self.ff = nn.Sequential(norm(d), linear(d, f), nn.GELU(), linear(f, d))
        self.init_decay(spec["decay_band_head_counts"])

    @torch.no_grad()
    def init_decay(self, counts):
        for up in self.up:
            up.bias.zero_()
        edges = (0.001, 0.004, 0.015, 0.05, 0.15)
        j = 0
        for i, n in enumerate(counts):
            self.a_log[j : j + n].uniform_(2**i, 2 ** (i + 1)).log_()
            dt = self.up[0].bias.view(self.heads, -1)[j : j + n]
            dt.uniform_(math.log(edges[i]), math.log(edges[i + 1])).exp_().expm1_().log_()
            j += n

    def forward(self, x, past=None, tap=False):
        batch, t, d = x.shape
        u = self.pre(x)
        raw = self.qkv(u).transpose(1, 2)
        tail_len = self.conv.kernel_size[0] - 1
        if past is None:
            memory = x.new_zeros(batch, self.heads, self.dim, self.dim, dtype=torch.float32)
            raw = F.pad(raw, (tail_len, 0))
        else:
            memory, tail = past
            raw = torch.cat([tail, raw], -1)
        conv = F.silu(depthwise(self.conv, raw).transpose(1, 2))
        gates = self.down(u).split(self.ranks, -1)
        shape = (batch, t, self.heads, self.dim)
        f, b, g, w = [proj(h).view(shape).float() for proj, h in zip(self.up, gates)]
        with torch.autocast(x.device.type, enabled=False):
            q, k, v = conv.float().view(batch, t, 3, self.heads, self.dim).unbind(2)
            q, k = [F.normalize(a, dim=-1, eps=1e-6) for a in (q, k)]
            log_a = -self.a_log.exp()[:, None] * F.softplus(f)
            args = (q * self.gamma.view(self.heads, -1), k, w.sigmoid() * v, log_a, 2 * b.sigmoid())
            o, memory = grouped_scan(
                *(z.transpose(1, 2) for z in args), memory, self.chunk,
                self.scan_group, self.scan_tile
            )
            metrics = active.get()
            if metrics is not None and len(metrics.ranges["log_decay"]) < 64:
                metrics.observe("log_decay", log_a)
                metrics.observe(
                    "state_norm", torch.linalg.vector_norm(memory.detach(), dim=(-2, -1))
                )
            reads = F.rms_norm(
                o.transpose(1, 2), (self.dim,), eps=1e-6
            ) * self.head_norm.weight.view(self.heads, -1)
        x = x + self.out((reads * F.silu(g)).reshape(batch, t, d))
        x = x + self.ff(x)
        return x, (memory, raw[..., -tail_len:].clone()), (q, reads) if tap else None


class Backbone(nn.Module):
    def __init__(self, c):
        super().__init__()
        b = c["backbone"]
        self.embed = nn.Embedding(b["vocab"], b["width"])
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList(
            Muir(b, c["numerics"]["parallel_scan_chunk"]) for _ in range(b["layers"])
        )
        self.final = norm(b["width"])
        self.tap = c["reader"]["tap_layer_1_based"] - 1
        self.indices = c["reader"]["tap_head_ids_0_based"]
        self.checkpointing = True

    def forward(self, ids, past=None, teacher=False):
        x = self.embed(ids)
        cache = []
        for i, layer in enumerate(self.layers):
            args = (x, None if past is None else past[i], i == self.tap)
            if self.checkpointing and self.training and torch.is_grad_enabled():
                x, state, tapped = checkpoint(layer, *args, use_reentrant=False)
            else:
                x, state, tapped = layer(*args)
            cache.append(state)
            if tapped is not None:
                q, r = (a[:, :, self.indices].flatten(2) for a in tapped)
                if teacher:
                    return None, cache, q, r
        return self.final(x), cache, q, r
