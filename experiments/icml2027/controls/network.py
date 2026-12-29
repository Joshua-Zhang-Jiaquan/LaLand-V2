"""Shared training and incremental decoding for the five matched AR controls."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.checkpoint import checkpoint

import model as block
from architecture import archive, vocabulary
from architecture.refinement import row_seeds
from . import attention, sparse
from .config import ModelConfig


def _checkpoint(function, *args):
    """Expose every tensor to outer replay, even inside nested cache records.

    Non-reentrant checkpoint saves only top-level tensor arguments through
    saved_tensors_hooks. Passing a tuple intact pins its tensor payload in a
    Python closure, beyond the reach of the enclosing checkpoint.
    """
    leaves, spec = tree_flatten(args)

    def invoke(*entries):
        return function(*tree_unflatten(entries, spec))

    return checkpoint(invoke, *leaves, use_reentrant=False, preserve_rng_state=False)


class State(NamedTuple):
    length: int
    layers: tuple
    last: torch.Tensor
    index: object
    mass: torch.Tensor


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        d, h = c.d_model, c.kv_heads * c.dh
        self.pre, self.mid = block.RMS(d), block.RMS(d)
        self.qkv = block.linear(d, d + 2 * h)
        self.out = block.linear(d, d)
        self.up = block.linear(d, 2 * c.ffn)
        self.down = block.linear(c.ffn, d)
        self.gamma = nn.Parameter(torch.zeros(c.n_heads, c.dh)) if c.family == "hybrid" else None

    def forward(self, x, rotation, past, read):
        c = self.cfg
        b, n, d = x.shape
        width = c.kv_heads * c.dh
        q, k, v = self.qkv(self.pre(x)).split([d, width, width], -1)
        q, k, v = [z.view(b, n, -1, c.dh).transpose(1, 2) for z in (q, k, v)]
        q, k = block.rope_rms(q, rotation), block.rope_rms(k, rotation)
        if c.family in ("dense", "window"):
            y, cache = attention.exact(q, k, v, past, c)
            mass = x.new_zeros((), dtype=torch.float32)
        elif c.family == "linear":
            y, cache = attention.linear(q, k, v, past)
            mass = x.new_ones((), dtype=torch.float32)
        else:
            y, cache, mass = sparse.sparse(q, k, v, past, read, self.gamma, c.adjusted)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, d))
        a, u = self.up(self.mid(x)).chunk(2, -1)
        return x + self.down(F.silu(a) * u), cache, mass


class Control(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.table = nn.Embedding(c.vocab_size, c.embed_width)
        self.projection = block.linear(c.embed_width, c.d_model)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.final = block.RMS(c.d_model)
        self.apply(block.LaLaLanD._init)
        for layer in self.layers:
            for proj in (layer.out, layer.down):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * c.layers))
        if c.family in ("sparse", "hybrid"):
            planes = archive.projections(c.embed_width, c.index_seed, self.table.weight.device)
            self.register_buffer("hash_planes", planes, persistent=False)

    @property
    def bos(self):
        return self.table.weight[self.cfg.mask_id]

    def owners(self):
        return {"H": 0, "L": sum(p.numel() for p in self.parameters())}

    def logits(self, hidden, cache=None):
        inner = F.linear(hidden, self.projection.weight.T)
        table = (
            self.table.weight[: self.cfg.text_vocab] if cache is None else vocabulary.view(cache)
        )
        return F.linear(inner, table).float()

    def rotation(self, x, offset):
        c = self.cfg
        with block.fp32(x):
            pos = offset + torch.arange(x.size(1), device=x.device, dtype=torch.float32)
            scale = c.rope_base ** (
                -torch.arange(0, c.dh, 2, device=x.device, dtype=torch.float32) / c.dh
            )
            theta = (pos[:, None] * scale).view(1, 1, x.size(1), -1)
            return theta.cos(), theta.sin()

    def _start(self, batch):
        # The first-token prior has no key in the clean archive.
        return self.final(self.projection(self.bos)).view(1, 1, -1).expand(batch, 1, -1)

    def hidden_causal(self, ids, state=None, *, diagnostics=None, ck=False, keep=0):
        """hidden[:,j] predicts ids[:,j]. Each cache entry maps to one clean position."""
        offset = 0 if state is None else state.length
        b, n = ids.shape
        if (
            n < 1
            or offset + n > self.cfg.max_seq
            or (state is not None and state.last.size(0) != b)
        ):
            raise ValueError("invalid context size or batch")
        previous = self._start(b) if state is None else state.last
        tokens = self.table(ids)
        read = index = None
        if self.cfg.family in ("sparse", "hybrid"):
            read, index = sparse.route(
                tokens,
                self.hash_planes,
                None if state is None else state.index,
                offset,
                diagnostics,
            )
            sparse.report(index, diagnostics)
        x = self.projection(tokens)
        rotation = self.rotation(x, offset)
        cache = []
        for i, layer in enumerate(self.layers):
            args = (x, rotation, None if state is None else state.layers[i], read)
            x, layer_cache, mass = _checkpoint(layer, *args) if ck and i >= keep else layer(*args)
            cache.append(layer_cache)
        full = self.final(x)
        next_state = State(offset + n, tuple(cache), full[:, -1:].clone(), index, mass)
        return torch.cat((previous, full[:, :-1]), 1), next_state

    @torch.no_grad()
    def commit(self, ids, state=None, seeds=42, diagnostics=None):
        if (
            ids.ndim != 2
            or ids.size(1) < 1
            or ids.dtype != torch.long
            or (ids < 0).any()
            or (ids >= self.cfg.text_vocab).any()
        ):
            raise ValueError("commit clean IDs only")
        for start in range(0, ids.size(1), 4096):
            part = ids[:, start : start + 4096]
            options = diagnostics
            if diagnostics is not None and "force" in diagnostics:
                r = (0 if state is None else state.length) % 32
                blocks = (part.size(1) + r + 31) // 32
                options = {
                    **diagnostics,
                    "force": diagnostics["force"][:, start // 32 : start // 32 + blocks],
                }
            _, state = self.hidden_causal(part, state, diagnostics=options)
        sparse.report(state.index, diagnostics)
        return state

    @torch.no_grad()
    def predict(
        self,
        state,
        greedy=True,
        seed=42,
        generate=True,
        diagnostics=None,
        prefix=None,
        return_state=False,
    ):
        device = self.bos.device
        if prefix is not None and prefix.ndim == 1:
            prefix = prefix[None]
        b = state.last.size(0) if state is not None else (len(prefix) if prefix is not None else 1)
        if prefix is None:
            prefix = torch.empty(b, 0, dtype=torch.long, device=device)
        if prefix.ndim != 2 or len(prefix) != b or prefix.size(1) >= 32:
            raise ValueError("prefix needs 0..31 clean IDs per row")
        if prefix.size(1):
            state = self.commit(prefix.to(device), state, diagnostics=diagnostics)
        elif diagnostics and any(
            k in diagnostics for k in ("force", "shuffle", "no_linear", "no_sparse")
        ):
            raise ValueError("apply interventions during prefix ingestion, before the cached read")
        length = 0 if state is None else state.length
        if length + (32 - prefix.size(1) if generate else 1) > self.cfg.max_seq:
            raise ValueError("insufficient context")
        if return_state and not generate:
            raise ValueError("cannot commit an unfinished block")
        last = self._start(b) if state is None else state.last
        mass = last.new_zeros(()) if state is None else state.mass
        index = None if state is None else state.index
        sparse.report(index, diagnostics)
        pages = (
            torch.full((b, 2), -1, dtype=torch.long, device=device)
            if index is None
            else index.selected[:, 0]
        )
        first = self.logits(last[:, 0])
        if not generate:
            return first, None, pages, mass
        rng = (
            None
            if greedy
            else [
                torch.Generator(device=device).manual_seed(i)
                for i in row_seeds(seed, b, device).cpu().tolist()
            ]
        )
        output = [prefix.to(device)]
        scores = first
        for j in range(prefix.size(1), 32):
            if greedy:
                token = scores.argmax(-1, keepdim=True)
            else:
                token = torch.stack(
                    [
                        torch.multinomial(scores[i].softmax(-1), 1, generator=g)
                        for i, g in enumerate(rng)
                    ]
                )
            output.append(token)
            if j < 31 or return_state:
                _, state = self.hidden_causal(token, state)
                if j < 31:
                    scores = self.logits(state.last[:, 0])
        result = (first, torch.cat(output, 1), pages, mass)
        return (*result, state) if return_state else result

    def _ce(self, h, y, table):
        return F.cross_entropy(self.logits(h, table), y, reduction="none")

    def _segment(self, ids, weights, state, ck, policy):
        keep, chunk, limit = (0, self.cfg.ce_chunk, 0) if policy is None else policy
        hidden, state = self.hidden_causal(ids, state, ck=ck, keep=keep)
        idx = weights.flatten().nonzero().flatten()
        features = hidden.flatten(0, 1).index_select(0, idx)
        targets = ids.flatten().index_select(0, idx)
        table = None
        if policy is not None and len(features) > chunk:
            table = vocabulary.cache(self.table.weight[: self.cfg.text_vocab])
        costs = []
        for f, y in zip(features.split(chunk), targets.split(chunk), strict=True):
            if not ck or (
                limit
                and (not ids.is_cuda or torch.cuda.memory_allocated(ids.device) < limit * 2**30)
            ):
                costs.append(self._ce(f, y, table))
            else:
                costs.append(_checkpoint(self._ce, f, y, table))
        per = hidden.new_zeros(ids.numel(), dtype=torch.float32).scatter(0, idx, torch.cat(costs))
        row = (per.view_as(ids) * weights).sum(-1)
        return torch.stack((row, state.mass.expand_as(row) * ids.size(1))), state

    def forward(
        self,
        ids,
        mask,
        t,
        weight,
        segment=4096,
        group=16,
        ck=True,
        policy=None,
        evidence=None,
        teacher=None,
        seeds=None,
    ):
        if evidence is not None or teacher is not None:
            raise ValueError("the single-pass controls consume no auxiliary targets")
        b, n = ids.shape
        if not 0 < n <= self.cfg.max_seq or n % 32 or segment <= 0 or segment % 32 or group < 1:
            raise ValueError("require an aligned positive stream")
        if t.shape != (b, n // 32) or mask.shape != (b, n // 32, 32) or weight.shape != mask.shape:
            raise ValueError("invalid block weight shape")
        if policy is not None:
            if len(policy) != 3 or n > 16384 or policy[1] < 1:
                raise ValueError("packed policy requires <=16K")
            segment = n

        def replay(begin, end, state):
            subtotal = 0
            for i in range(begin, end, segment):
                j = min(i + segment, end)
                args = (ids[:, i:j], weight[:, i // 32 : j // 32].reshape(b, -1), state, ck, policy)
                z, state = (
                    _checkpoint(self._segment, *args)
                    if ck and policy is None
                    else self._segment(*args)
                )
                subtotal = subtotal + z
            return subtotal, state

        total = 0
        state = None
        for i in range(0, n, group * segment):
            args = (i, min(n, i + group * segment), state)
            z, state = _checkpoint(replay, *args) if ck and n > group * segment else replay(*args)
            total = total + z
        row, mass = total.unbind()
        zeros = torch.zeros_like(row)
        return row, zeros, mass.mean() / n, zeros


def build_model(cfg):
    if isinstance(cfg, dict):
        cfg = ModelConfig(**cfg)
    if not isinstance(cfg, ModelConfig):
        raise TypeError("build_model requires a controls.ModelConfig")
    return Control(cfg)
