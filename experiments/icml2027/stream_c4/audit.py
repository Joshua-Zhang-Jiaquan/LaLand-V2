"""Generated, matched CPU probes for the original four-reader implementations."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path

import torch

from architecture import corruption, network, vocabulary
from cycle_three import alignment
from cycle_four import reader
from training.train import optimizer
from cycle_four import model
from data import sha
from stream_cast import candidate
from stream_cast.replay import CastCounter

from . import MODES, make, require, row_scope


@contextmanager
def trace_scope(recorder):
    """Exclude only CausalBias construction. No operation on model inputs changes."""
    from controls import attention
    from torch.utils._python_dispatch import _disable_current_modes

    constructor = attention.causal_lower_right

    def factory(m, n):
        with _disable_current_modes():
            return constructor(m, n)

    with patch.object(attention, "causal_lower_right", factory), recorder:
        yield


class Audit(CastCounter):
    def __init__(self, net):
        super().__init__(net)
        self.ops = [Counter(), Counter()]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        count = self.ops[int(self.backward)]
        if func is torch.ops.aten.mm.default or func is torch.ops.aten.bmm.default:
            x, y = args[:2]
            count["matrix"] += 2 * x.numel() * y.shape[-1]
            count["matmuls"] += 1
            if func is torch.ops.aten.mm.default and tuple(y.shape) == self.shape[::-1]:
                count["vocabulary_shape_mm"] += 1
        if func is torch.ops.aten._log_softmax.default:
            count["log_softmax"] += 1
        return super().__torch_dispatch__(func, types, args, kwargs)


def rows():
    g = torch.Generator().manual_seed(42)
    x = torch.randint(0, 96, (2, 256), generator=g)
    # Repeated key and continuing records on both sides of a segment cut.
    x[:, 124:128] = x[:, 16:20]
    x[:, 128:132] = x[:, 20:24]
    return [x[i : i + 1].clone() for i in range(2)]


def machine(arm, mode):
    torch.manual_seed(42)
    net = make(arm, mode).train()
    require(
        isinstance(net.refiner, model.ResidualReader) == (arm in ("F2", "H2"))
        and net.cfg == model.preset(arm, "tiny"),
        "different configuration",
    )
    opt = optimizer(net, False)
    return net, opt


def bytes_of(t):
    y = t.detach().cpu().contiguous().reshape(-1)
    require(bool(torch.isfinite(y).all()), "non-finite tensor")
    return y.view(torch.uint8).numpy().tobytes()


def signature(tensors):
    h = hashlib.sha256()
    for k, t in sorted(tensors.items()):
        h.update(str((k, t.dtype, list(t.shape))).encode())
        h.update(bytes_of(t))
    return h.hexdigest()


def optimizer_arrays(net, opt):
    params = dict(net.named_parameters())
    return {
        name + "." + k: v.clone()
        for name, param in params.items()
        if param in opt.state
        for k, v in opt.state[param].items()
    }


def snapshot(net, opt):
    return dict(
        model={k: v.detach().clone() for k, v in net.state_dict().items()},
        optimizer=optimizer_arrays(net, opt),
    )


def restore(net, opt, arm, mode):
    require(getattr(net, "_lease", None) is None, "live row at checkpoint")
    stream = io.BytesIO()
    torch.save((net.state_dict(), opt.state_dict()), stream)
    stream.seek(0)
    weights, states = torch.load(stream, map_location="cpu", weights_only=True)
    other, optimizer = machine(arm, mode)
    other.load_state_dict(weights, strict=True)
    optimizer.load_state_dict(states)
    before, after = snapshot(net, opt), snapshot(other, optimizer)
    require(
        all(signature(before[k]) == signature(after[k]) for k in before),
        "restore mismatch",
    )
    return other, optimizer


def step(net, opt, ids, seed, group, *, audit=True):
    from contextlib import nullcontext

    args = corruption(ids, torch.zeros_like(ids), seed, decoder="ar")
    opt.zero_grad(set_to_none=True)
    recorder = Audit(net) if audit else None
    with row_scope(net) as lease, trace_scope(recorder) if audit else nullcontext():
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            stats = net(ids, *args, segment=64, group=group, seeds=[seed])
            loss = stats[0].sum() / ids.numel()
        if audit:
            recorder.backward = True
        loss.backward()
    require(getattr(net, "_lease", None) is None, "vocabulary lease escaped row")
    values = {}
    for name, p in net.named_parameters():
        if p.requires_grad:
            require(
                p.grad is not None and torch.isfinite(p.grad).all(),
                "missing or invalid gradient",
            )
            values[name] = p.grad.clone()
    outputs = {str(i): t.detach().clone() for i, t in enumerate(stats)}
    torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    record = snapshot(net, opt)
    record.update(stats=outputs, gradients=values)
    counts = {}
    if audit:
        counts = dict(
            conversions=recorder.calls,
            forward=dict(recorder.ops[0]),
            backward=dict(recorder.ops[1]),
            lease=asdict(lease) if lease is not None else None,
        )
        if lease is not None:
            require(recorder.calls == [1, 0], "unexpected table conversions")
    return record, counts


def trace(arm, mode, group, audit=True):
    require(group in (2, 4), "wrong generated protocol")
    net, opt = machine(arm, mode)
    initial = signature(net.state_dict())
    trace = []
    for i, ids in enumerate(rows()):
        trace.append(step(net, opt, ids, 42 + i, group, audit=audit))
        if not i:
            net, opt = restore(net, opt, arm, mode)
    return initial, trace


def compare(ref, new):
    require(ref.keys() == new.keys(), "different inventory")
    changes = []
    for k in ref:
        x, y = ref[k], new[k]
        require(x.shape == y.shape and x.dtype == y.dtype, "shape or type changed")
        if bytes_of(x) != bytes_of(y):
            changes.append(float((x.double() - y.double()).abs().max()))
    return dict(
        tensors=len(ref),
        different=len(changes),
        max_abs=max(changes, default=0.0),
        digest=signature(new),
    )


def study(arm, group):
    initial, ref = trace(arm, "native", group)
    all_modes = {}
    for mode in MODES:
        start, current = (initial, ref) if mode == "native" else trace(arm, mode, group)
        require(start == initial, "initialization differs")
        checks = []
        for (before, _), (after, counts) in zip(ref, current, strict=True):
            checks.append(
                dict(
                    counts=counts,
                    categories={k: compare(before[k], after[k]) for k in before},
                )
            )
        all_modes[mode] = checks
    return dict(arm=arm, group=group, initial=initial, variants=all_modes)


def main():
    require(torch.get_num_threads() == 1, "need a single CPU thread")
    torch.use_deterministic_algorithms(True)
    root = Path(__file__).parent
    files = (
        root / "DESIGN.md",
        root / "__init__.py",
        Path(__file__),
        Path(candidate.__file__),
        Path(model.__file__),
        Path(model.previous.__file__),
        *(Path(m.__file__) for m in (network, vocabulary, alignment, reader)),
    )
    rows = [study(a, g) for a in model.ARMS for g in (4, 2)]
    failures = {
        mode: sum(
            int(any(v["different"] for v in c["categories"].values()))
            for item in rows
            for c in item["variants"][mode]
        )
        for mode in MODES
    }
    print(
        json.dumps(
            dict(
                scope="tiny-CPU-BF16-synthetic",
                seed=42,
                segment=64,
                length=256,
                torch=str(torch.__version__),
                source=hashlib.sha256(
                    "".join(sha(p) for p in files).encode()
                ).hexdigest(),
                nonidentical_updates=failures,
                studies=rows,
            ),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
