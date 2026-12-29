"""Trace synthetic CPU FakeTensor shapes for a single packed rank or streamed row.

This module records logical matrix work and sampled tensor payload. It never
loads training examples, checkpoints or GPU telemetry and makes no admission
decisions. The dense fused kernel and tiled-window fallback are shape models.
"""

import argparse
import gc
import json
import math
from contextlib import nullcontext
from dataclasses import dataclass, replace
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

import architecture
import controls
import model as legacy
from controls import attention

GIB = 2**30
# Model names are explicit so callers cannot supply arbitrary configuration code.
# Research arms other than the pilot use direct evidence supervision.
RESEARCH = {
    "evidence": {},
    "evidence-copy": {"copy_dim": 64},
    "flat-copy": {"copy_dim": 64, "hierarchy": False},
    "ar-copy": {"copy_dim": 64, "decoder": "ar"},
    "flat-ar-copy": {"copy_dim": 64, "hierarchy": False, "decoder": "ar"},
    "indexed-loop": {
        "copy_dim": 64,
        "memory": "gated",
        "retrieval": "indexed",
        "refinement": "deterministic",
        "rounds": 2,
    },
}
ARMS = ("legacy", *RESEARCH, *controls.FAMILIES)
KEEP = {"dense": 12, "linear": 10, "sparse": 10, "hybrid": 8, "window": 6}


@dataclass(frozen=True)
class Case:
    arm: str
    size: str = "200m"
    policy: tuple | None = None
    stream: tuple | None = None
    stream_ce: int = 256

    def __post_init__(self):
        if self.arm not in ARMS or self.size not in ("tiny", "200m", "1b"):
            raise ValueError("unsupported arm or size")
        if self.stream is not None:
            object.__setattr__(self, "stream", tuple(self.stream))
            if self.arm == "legacy" or self.policy is not None:
                raise ValueError("stream research or controls without a packed policy")
            if self.stream_ce not in (256, 512, 1024, 1536):
                raise ValueError("unsupported streamed CE projection")
            s, pieces, group = self.stream
            if (
                any(type(v) is not int or v <= 0 for v in self.stream)
                or s % 32
                or pieces > 4
                or group > 4
                or s * pieces > (512 if self.size == "tiny" else 65536)
            ):
                raise ValueError("use at most four aligned segments and 65,536 positions")
            return
        if self.stream_ce != 256:
            raise ValueError("a streaming projection requires --stream")
        if self.arm == "legacy" and self.size == "1b":
            raise ValueError("the legacy reference has no 1B preset")
        if self.policy is None:
            policy = (KEEP.get(self.arm, 12), 1024, 65)
            if self.arm == "legacy":
                policy = (12, 1536, 64)
            if self.size == "1b":
                policy = (1, 1024, 60)
            if self.size == "tiny":
                policy = (1, 64, 1)
            object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "policy", tuple(self.policy))
        keep, chunk, cap = self.policy
        if (
            any(type(v) is not int for v in self.policy)
            or not 0 <= keep <= 36
            or not 32 <= chunk <= 4096
            or not 0 <= cap <= 80
        ):
            raise ValueError("invalid packed policy")

    def build(self):
        if self.arm == "legacy":
            return legacy.LaLaLanD(legacy.tiny(True) if self.size == "tiny" else legacy.pilot(True))
        library = architecture if self.arm in RESEARCH else controls
        options = (
            {"supervision": "evidence", **RESEARCH[self.arm]}
            if self.arm in RESEARCH
            else {"family": self.arm}
        )
        cfg = library.preset(self.size, **options)
        if self.stream:
            cfg = replace(cfg, ce_chunk=self.stream_ce)
        return library.build_model(cfg)


class Payload(TorchDispatchMode):
    """Track distinct storage lifetimes. Never retain tensor objects for counting."""

    def __init__(self, model, positions, active):
        super().__init__()
        self.positions = positions
        self.active = active
        self.params = sum(x.numel() for x in model.parameters())
        self.trainable = sum(x.numel() for x in model.parameters() if x.requires_grad)
        # Two Adam moments and one gradient bucket, all FP32. Parameters are
        # counted by storage below. Temporary individual gradients add to this.
        self.persistent = 12 * self.trainable
        self.refs = {}
        self.high = 0
        self.events = 0
        self.ce = []
        self.mm = 0
        self.fused = 0
        self.kind = "initial"
        for x in model.parameters():
            self.record(x, minimum=0)
        self.measure("initial")

    def record(self, tensor, minimum=2**17):
        if not isinstance(tensor, FakeTensor):
            raise RuntimeError("real allocation encountered in shape-only run")
        s = tensor.untyped_storage()
        size = s.nbytes()
        if size >= minimum:
            self.refs[StorageWeakRef(s)] = size
        return size

    def measure(self, tag):
        self.refs = {r: n for r, n in self.refs.items() if not r.expired()}
        live = self.persistent + sum(self.refs.values())
        if live > self.high:
            self.high, self.kind = live, tag
        return live

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # The exact values of targets and noise are immaterial to these shapes.
        if func is torch.ops.aten.nonzero.default:
            if args[0].shape != (self.positions,):
                raise ValueError("unexpected data-dependent operation")
            out = torch.empty((self.active, 1), dtype=torch.long)
        else:
            out = func(*args, **(kwargs or {}))
        tag = func._schema.name
        if tag in ("aten::mm", "aten::bmm", "aten::addmm"):
            x, y = args[-2:]
            self.mm += 2 * x.numel() * y.size(-1)
        tensors = (t for t in tree_flatten(out)[0] if torch.is_tensor(t))
        largest = max((self.record(t) for t in tensors), default=0)
        self.events += 1
        if largest >= 2**26 or self.events % 40 == 0:
            self.measure(tag)
        return out


class Retain:
    """Emulate the model's CE retention decision without invoking the CUDA allocator.

    The CPU models test the truth of limit on every CE chunk. Return the
    synthetic device check at that exact point, leaving the model unchanged.
    """

    def __init__(self, trace, cap):
        self.trace, self.cap = trace, cap

    def __bool__(self):
        value = self.trace.measure("before_ce")
        self.trace.ce.append(value)
        return value < self.cap * GIB


def dense_proxy(trace):
    """Visible pairs for fused GQA. Save Q/K/V, output and log-sum-exp."""

    class Dense(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            out = torch.empty_like(q)
            lse = torch.empty(q.shape[:-1], dtype=torch.float32)
            ctx.save_for_backward(q, k, v, out, lse)
            # Right-aligned triangle on cached appends. One query sees all keys.
            ctx.work = q.numel() * (2 * k.size(2) - q.size(2) + 1) // 2
            trace.fused += 4 * ctx.work
            return out

        @staticmethod
        def backward(ctx, grad):
            q, k, v, _, _ = ctx.saved_tensors
            trace.fused += 10 * ctx.work
            return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    return Dense.apply


def window_proxy(q, k, v, window, tile):
    """Conservative explicit FP32 rectangle for all tiles in one synthetic batch.

    The real implementation bounds its working set by grouping tiles. Here we
    assume expanded GQA and retain an explicit probability tensor. Arithmetic
    counts include the rectangular part masked out by sliding attention.
    """
    b, h, n, d = q.shape
    length = window + tile - 1
    tail = (-n) % tile
    pad = window - 1 - (k.size(2) - n)
    if pad < 0:
        raise ValueError("invalid sliding cache")

    def views(x):
        expanded = F.pad(x, (0, 0, pad, tail)).unfold(2, length, tile).transpose(-1, -2)
        return expanded.float().repeat_interleave(h // x.size(1), 1)

    with torch.autocast("cpu", enabled=False):
        query = F.pad(q, (0, 0, 0, tail)).reshape(b, h, -1, tile, d).float()
        logits = query @ views(k).transpose(-1, -2)
        out = logits.softmax(-1) @ views(v)
    return out.flatten(2, 3)[:, :, :n].to(q.dtype)


def probe(case):
    """No real tensors, checkpoint files, tokenizer, held-out rows or GPUs."""
    return _sample(case)


def _sample(case, projected=None):
    if not isinstance(case, Case):
        raise TypeError("use a bounded Case")
    if case.stream:
        segment, pieces, group = case.stream
        batch, n = 1, segment * pieces
    else:
        n = segment = 128 if case.size == "tiny" else 16384
        batch = 4
    with torch.random.fork_rng(devices=[]), FakeTensorMode(allow_fallback_kernels=False):
        net = case.build()
        ar = getattr(net.cfg, "decoder", "diffusion") == "ar"
        plain = segment if ar else 5 * segment // 8
        # Three plain rows plus one linked row in the packed fixture. The
        # streamed fixture models one plain row with no preceding history.
        active = plain if case.stream else 3 * plain + 64
        tr = Payload(net, batch * segment, active)
        x = torch.zeros(batch, n, dtype=torch.long)
        mask = torch.zeros(batch, n // 32, 32, dtype=torch.bool)
        t = torch.zeros(batch, n // 32, dtype=torch.long)
        weight = torch.zeros_like(mask, dtype=torch.float32)
        opts = {}
        if case.arm in RESEARCH:
            opts["evidence"] = torch.zeros(batch, n // 32, 2, dtype=torch.long)
        if case.stream:
            opts.update(segment=segment, group=group)
            chunk = case.stream_ce
        else:
            keep, chunk, cap = case.policy
            opts.update(policy=(keep, chunk, Retain(tr, cap)))
        attention_mode = nullcontext()
        if case.arm == "dense":
            attention_mode = patch.object(attention, "sdpa", dense_proxy(tr))
        if case.arm == "window":
            attention_mode = patch.object(attention, "banded", window_proxy)
        with attention_mode, tr:
            with torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
                inputs = x, mask, t, weight
                outputs = (
                    net(*inputs, **opts) if projected is None else projected(net, inputs, opts, tr)
                )
                loss = sum(v.sum() for v in outputs)
            tr.measure("after_forward")
            forward_peak = tr.high
            forward_work = tr.mm + tr.fused
            loss.backward()
        if case.policy and len(tr.ce) != math.ceil(active / chunk):
            raise RuntimeError("CE retention policy changed")
        if any(p.grad is None for p in net.parameters() if p.requires_grad):
            raise RuntimeError("training graph is incomplete")
        return dict(
            arm=case.arm,
            size=case.size,
            policy=list(case.policy) if case.policy else None,
            stream=list(case.stream) if case.stream else None,
            stream_ce=case.stream_ce if case.stream else None,
            hypothetical_stream_ce=case.stream_ce != 256,
            synthetic=True,
            positions=batch * n,
            active_targets=active * n // segment,
            parameters=tr.params,
            trainable_parameters=tr.trainable,
            chunks=math.ceil(active / chunk) * (n // segment),
            retained_chunks=sum(v < cap * GIB for v in tr.ce) if case.policy else 0,
            before_ce_gib=round(tr.ce[0] / GIB, 3) if case.policy else None,
            forward_peak_gib=round(forward_peak / GIB, 3),
            sampled_peak_gib=round(tr.high / GIB, 3),
            sampled_peak_operator=tr.kind,
            forward_matrix_flops=forward_work,
            matrix_flops=tr.mm + tr.fused,
            attention_proxy={"dense": "fused right-aligned", "window": "explicit tiled FP32"}.get(
                case.arm
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=ARMS)
    parser.add_argument("--size", default="200m", choices=("tiny", "200m", "1b"))
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--policy", type=int, nargs=3, metavar=("KEEP", "CHUNK", "LIMIT"))
    opts.add_argument("--stream", type=int, nargs=3, metavar=("SEGMENT", "PIECES", "GROUP"))
    parser.add_argument("--stream-ce", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for arm in args.arms:
        result = probe(Case(arm, args.size, args.policy, args.stream, args.stream_ce))
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
