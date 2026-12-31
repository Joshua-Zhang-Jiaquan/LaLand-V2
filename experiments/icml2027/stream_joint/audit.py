"""Generated one-rank CPU comparison. No production inputs or trainer entry point."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
import gc
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from confirmation_training.binding import bind
from cycle_four import model
from data import Bundle
from decoder_layout import model as layout
import stream_c4
from stream_c4 import audit as reference
from stream_cast.candidate import require
from stream_cast.replay import adam, exact, gradients
from stream_outer.audit import _measure
from target_offsets import _Selection
from training import objective

from . import inputs
from .model import make


def generated(step):
    width = (64, 160)[step - 1]
    data = object.__new__(Bundle)
    data.x = np.random.default_rng(740 + step).integers(0, 96, size=(4, width), dtype=np.uint32)
    data.rows = [dict(task="plain", answers=[]) for _ in range(4)]
    if step == 1:
        data.rows[3] = dict(task="related", answers=[(32, 43)])
    else:
        data.x[:, 124:132] = data.x[:, 16:24]
        data.rows[0] = dict(task="related", answers=[(64, 72), (128, 131)])
    recipe = SimpleNamespace(
        model="research",
        architecture={"decoder": "ar"},
        seed=42,
        stream={str(width): [64, 2]},
        answer_weight=0.05,
        answer_norm=True,
        router_norm=True,
        router_weight=0.0,
        state_weight=0.0,
    )
    return data, recipe, objective.Batch.from_rows(data.rows, width)


class CounterMode(TorchDispatchMode):
    """Observe eager ATen calls, including backward and checkpoint recomputation."""

    def __init__(self, c):
        super().__init__()
        self.scores = (c.kv_heads, 32 * c.n_heads // c.kv_heads, 80)
        self.phase = "forward"
        self.calls = {
            p: Counter(nonzero=0, score_fill=0, gradient_fill=0, layouts=0, views=0)
            for p in ("forward", "backward")
        }
        self.visits = []

    @property
    def current(self):
        return self.calls[self.phase]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.nonzero.default:
            x = args[0]
            if x.dtype == torch.float32 and x.ndim == 1 and x.numel() in (32, 64):
                self.current["nonzero"] += 1
        elif func is torch.ops.aten.masked_fill.Scalar:
            x, _, fill = args[:3]
            if x.ndim == 5 and x.dtype == torch.float32 and x.shape[-3:] == self.scores:
                require(fill in (0.0, -torch.inf), "unexpected score fill")
                self.current["score_fill" if fill else "gradient_fill"] += 1
        return func(*args, **(kwargs or {}))

    def observe_layout(self, c, ok, bg):
        self.current["layouts"] += 1
        return layout.layout(c, ok, bg)


def machine(arm, mode, joint):
    torch.default_generator.manual_seed(42)
    net = (make if joint else stream_c4.make)(arm, mode, ce_chunk=13)
    return net.train(), reference.optimizer(net, False)


def _registration(pair):
    net, opt = pair
    names = {id(p): k for k, p in net.named_parameters()}
    return (
        [(k, p.shape, p.stride(), p.dtype, p.requires_grad) for k, p in net.named_parameters()],
        list(net.state_dict()),
        list(dict(net.named_buffers())),
        [[names[id(p)] for p in group["params"]] for group in opt.param_groups],
    )


def _row(pair, data, recipe, batch, step, member, meter, joint):
    net, _ = pair
    adapter = inputs if joint else objective.inputs
    row, flag, seeds = adapter(data, 0, [member], step, torch.device("cpu"), recipe)
    weight = row[3].weight if joint else row[3]
    expected = [torch.from_numpy(np.flatnonzero(x.numpy())) for x in weight.flatten().split(64)]
    segment, ce = net._segment, net._ce

    def visit(*args):
        part, offset = args[3], args[5]
        meter.visits.append((meter.phase, "segment", offset))
        require(isinstance(part, _Selection) == joint, "wrong input adapter")
        if joint:
            require(
                part.offset == offset and torch.equal(part.index, expected[offset // 64]),
                "incorrect active offsets",
            )
            meter.current["views"] += 1
        return segment(*args)

    def project(*args):
        meter.visits.append((meter.phase, "ce", len(args[0])))
        return ce(*args)

    meter.phase = "forward"
    with ExitStack() as scope:
        scope.enter_context(patch.object(net, "_segment", visit))
        scope.enter_context(patch.object(net, "_ce", project))
        if joint:
            scope.enter_context(patch.object(net, "_layout", meter.observe_layout))
        lease = scope.enter_context(stream_c4.row_scope(net))
        scope.enter_context(_measure(net, meter))
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            out = net(*row, segment=64, group=2, seeds=seeds)
            loss, stats = objective.combine(out, flag, batch, recipe, 1)
        meter.phase = "backward"
        loss.backward()
    require(
        layout._active.get() is None and getattr(net, "_lease", None) is None, "row state escaped"
    )
    return (
        *row[:3],
        weight,
        flag,
        seeds,
        *(x.detach() for x in out),
        loss.detach(),
        stats,
        asdict(lease) if lease else None,
    )


def _update(pair, step, meter, joint):
    net, opt = pair
    data, recipe, batch = generated(step)
    require(batch.labels == 11 and batch.plain == 3, "unexpected denominators")
    opt.zero_grad(set_to_none=True)
    outputs = [_row(pair, data, recipe, batch, step, i, meter, joint) for i in range(batch.size)]
    grads = {name: g.clone() if g is not None else None for name, g in gradients(net).items()}
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    return outputs, grads, norm, gradients(net), net.state_dict(), adam(net, opt, step)


def check(arm, mode):
    require(torch.get_num_threads() == 1, "single CPU thread required")
    control, trial = (machine(arm, mode, joint) for joint in (False, True))
    original, combined = (CounterMode(net.cfg) for net, _ in (control, trial))
    require(type(control[0]).forward is type(trial[0]).forward, "outer checkpoint path changed")
    exact(control[0].state_dict(), trial[0].state_dict(), "initialization")
    for step in (1, 2):
        if step == 2:

            def restart(pair, joint):
                restore = bind(reference.restore, machine=lambda a, m: machine(a, m, joint))
                return restore(*pair, arm, mode)

            control, trial = restart(control, False), restart(trial, True)
        require(_registration(control) == _registration(trial), "changed registration order")
        before = _update(control, step, original, False)
        after = _update(trial, step, combined, True)
        exact(before, after, "row inputs and losses, gradients and optimizer")
        require(original.visits == combined.visits, "changed segment or CE order")
    for phase in ("forward", "backward"):
        counts = Counter(kind for when, kind, _ in original.visits if when == phase)
        original.calls[phase].update(counts)
        combined.calls[phase].update(counts)
    result = dict(reference=original.calls, joint=combined.calls)
    validate(result, len(trial[0].body))
    return result


def validate(result, layers):
    """Reject a candidate falling back to either baseline operation."""
    for phase in ("forward", "backward"):
        baseline = result["reference"][phase]
        trial = result["joint"][phase]
        require(
            baseline["ce"] == trial["ce"] > 0
            and baseline["segment"] == trial["segment"] == trial["views"]
            and baseline["layouts"] == baseline["views"] == trial["nonzero"] == 0
            and baseline["nonzero"] == trial["layouts"] == trial["views"]
            and baseline["score_fill"] == 2 * trial["score_fill"] > 0
            and baseline["gradient_fill"] == 2 * trial["gradient_fill"],
            "missing target or decoder effect",
        )
        if phase == "forward":
            require(
                trial["views"] == 16
                and trial["ce"] == 58
                and trial["score_fill"] == 16 * layers
                and not trial["gradient_fill"],
                "wrong forward coverage",
            )
        else:
            # The second update uses three segments in two groups, including
            # a singleton tail. Group replay enters extra segment bodies.
            require(
                trial["views"] > 16 and trial["gradient_fill"] == 16 * layers,
                "missing nested or gradient replay",
            )


def report():
    cases = {}
    with torch.random.fork_rng(devices=[]):
        for arm in model.ARMS:
            cases[arm] = {}
            for mode in ("native", "both"):
                cases[arm][mode] = check(arm, mode)
                gc.collect()
    return dict(
        optimizer_steps_per_run=2,
        strict_restarts_per_run=1,
        widths=[64, 160],
        segment=64,
        group=2,
        ce_chunk=13,
        results=cases,
    )


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
