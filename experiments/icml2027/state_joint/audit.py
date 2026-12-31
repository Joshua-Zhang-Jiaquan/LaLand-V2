"""Generated single-process paired training and operator counts."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from confirmation_training.binding import bind
from decoder_layout import model as layout
import state_empty
from state_loop import model, recipe
import state_speed
from state_speed.tests.test_speed import fixture
from stream_c4 import audit as reference
from stream_cast.candidate import require
from stream_cast.replay import adam, exact, gradients
from stream_joint.audit import CounterMode, _registration
from stream_outer.audit import _measure
from target_offsets import _Selection
from training import objective
from . import inputs, make, observe, row_scope


def settings(arm):
    c = recipe.Recipe(**recipe.design(arm))
    return SimpleNamespace(**dict(vars(c), stream={"256": [64, 2], "288": [64, 2]}, lr=c.lr))


def machine(arm, joint):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        net = (make if joint else state_empty.make)(arm)
    return net, reference.optimizer(net, False)


def _row(net, joint, meter, cfg, data, target, batch, step, member):
    adapter = inputs if joint else objective.inputs
    row, flag, seeds = adapter(data, 0, [member], step, torch.device("cpu"), cfg)
    weight = row[-1].row.weight if joint else row[-1]
    expected = [torch.from_numpy(np.flatnonzero(x.numpy())) for x in weight.flatten().split(64)]
    cuts = list(range(0, batch.width, 64))
    require(sum(map(len, expected)) == (11 if flag.item() else batch.width), "unexpected labels")
    meter.phase = "forward"
    with ExitStack() as stack:
        trace = stack.enter_context((observe if joint else state_speed.observe)(net))
        wrap = trace.wrap

        def instrument(fn, group, lease):
            visit = wrap(fn, group, lease)
            if group:
                return visit

            def checked(*args):
                part, offset = args[3], args[5]
                meter.current["segments"] += 1
                if joint:
                    require(
                        type(part) is _Selection
                        and part.offset == offset
                        and torch.equal(part.index, expected[offset // 64]),
                        "changed target order",
                    )
                    meter.current["views"] += 1
                return visit(*args)

            return checked

        stack.enter_context(patch.object(trace, "wrap", instrument))
        if joint:
            stack.enter_context(patch.object(net, "_layout", meter.observe_layout))
        counts = stack.enter_context(row_scope(net))
        stack.enter_context(_measure(net, meter))
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            out = net(*row, segment=64, group=2, seeds=seeds, teacher=target[member : member + 1])
            loss, stats = objective.combine(out, flag, batch, cfg, 1)
        meter.phase = "backward"
        loss.backward()
    require(
        layout._active.get() is None
        and net._lease is net._trace is None
        and trace.forward == trace.registered == cuts == sorted(trace.backward)
        and not (trace.nested or trace.group_replay or trace.rebuilt)
        and counts.forward == counts.replay == len(cuts)
        and counts.projections == 2 * sum(map(len, expected)),
        "wrong segment replay or target coverage",
    )
    return (
        row[:3],
        weight,
        flag,
        seeds,
        asdict(counts),
        trace.groups,
        trace.backward,
        [v.detach() for v in (*out, loss, stats)],
        deepcopy(gradients(net)),
    )


def _step(pair, joint, meter, cfg, sample, step):
    net, opt = pair
    data, target = sample
    batch = objective.Batch.from_rows(data.rows, target.size(1))
    for group in opt.param_groups:
        group["lr"] = cfg.lr(step, step * 524288)
    opt.zero_grad(set_to_none=True)
    rows = [_row(net, joint, meter, cfg, data, target, batch, step, i) for i in range(batch.size)]
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    require(step == 1 or norm.item() > 1.0, "clipping was inactive")
    opt.step()
    require(
        net.witness
        == dict(backward=3 * len(range(0, batch.width, 64)) + 3, empty=step, empty_replay=step),
        "empty tiles changed",
    )
    return rows, norm, gradients(net), net.state_dict(), adam(net, opt, step)


def validate(data):
    for phase in ("forward", "backward"):
        a, b = (data[key][phase] for key in ("state_empty", "state_joint"))
        require(
            a["segments"] == b["segments"] == 36
            and a["views"] == a["layouts"] == b["nonzero"] == 0
            and a["nonzero"] == b["views"] == b["layouts"] == 36
            and a["score_fill"] == 2 * b["score_fill"] == 288
            and a["gradient_fill"] == 2 * b["gradient_fill"] == (288 if phase == "backward" else 0),
            f"unexpected operation counts {data}",
        )


def compare(arm):
    require(
        torch.get_num_threads() == 1 and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "one CPU thread only",
    )
    cfg = settings(arm)
    pairs = [machine(arm, joint) for joint in (False, True)]
    meters = [CounterMode(net.cfg) for net, _ in pairs]
    restart = bind(reference.restore, machine=machine)
    for step in (1, 2):
        if step == 2:
            pairs = [restart(*pair, arm, bool(i)) for i, pair in enumerate(pairs)]
        exact(*map(_registration, pairs), "registration order")
        exact(*(dict(net.named_buffers()) for net, _ in pairs), "teacher basis")
        exact(*(net.state_dict() for net, _ in pairs), "parameters")
        sample = fixture(step)
        original = sample[1].clone()
        a, b = [_step(pair, bool(i), meters[i], cfg, sample, step) for i, pair in enumerate(pairs)]
        exact(a, b, "inputs, replay, rows, accumulated gradients, clipping and AdamW")
        exact(original, sample[1], "teacher mutation")
    report = dict(state_empty=meters[0].calls, state_joint=meters[1].calls)
    validate(report)
    return report


if __name__ == "__main__":
    print(json.dumps({arm: compare(arm) for arm in model.ARMS}, sort_keys=True, indent=2))
