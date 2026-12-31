"""Disposable sequencing only. No launch, training credit, filesystem or scheduling policy."""

from hashlib import sha256

import torch

from cycle_four import replay
import state_measure as m
import state_observe as obs
from state_profiles import _operators, _workers
from state_trace import _ranks
from state_trial import Trial
from stream_update.state import fingerprint
from training import execution, train
from training.execution import Trace
from vocab_qualify.protocol import check, pin
from . import checkpoints as cp

__all__ = ["run"]


def _schedule(t):
    spec = m._plan(t.plan)
    plan_pin, slot = t._tag
    start, n = spec["start"], spec["width"]
    check(
        type(slot) is int
        and slot in (0, 1)
        and plan_pin == m.digest(t.plan)
        and t.mode == t.plan["order"][slot]
        and m._same(spec, t.spec)
        and m._same(t.identity, t.plan["identity"])
        and not t.order.events
        and t.order.next == "load"
        and t.recipe.steps == start + 120
        and obs.sampler(t.schedule) == t.plan["sampler"],
        "need a fresh matching trial and complete schedule",
    )
    for offset, (at, _) in enumerate(t.schedule, 1):
        step = start + offset
        stage, width, batch = train.STEPS[step - 1]
        check(
            type(at) is obs.Address
            and at.step == step
            and train.STARTS[stage] == start + 1
            and width == at.width == n
            and batch == 16
            and at.begin == replay.ROWS[step - 1]
            and at.fields()[1] == replay.TOKENS[step]
            and at.release == t.releases[cp.name(at.packet)],
            "wrong training address",
        )
    return plan_pin


def _sample(t):
    """Bind the native numerical sample to this rank's event including the clipped gradients."""
    values = train.sample(t.net, t.opt)
    gradients = torch.cat(
        [
            p.grad.detach().flatten()[:: max(1, p.numel() // 16)][:16]
            for p in t.net.parameters()
            if p.requires_grad
        ]
    ).cpu()
    witness = t.order.events[-1]["workers"][t.rank]["sample"]
    check(
        values.shape == (m.SAMPLE_VALUES,)
        and gradients.shape == (t.spec["gradient_values"],)
        and fingerprint(dict(qualification=values, clipped_gradients=gradients)) == witness,
        "unbound restart sample",
    )
    return values


def _compare(t, step, first, credited, *, probe):
    def compare():
        result = train.replay_check(first[0], credited[0], first[1], credited[1])
        if probe:
            result["exact"] = result["max_abs"] == 0 and not any(
                result["loss_differences"].values()
            )
        return result

    checks = t._boundary("probe-check" if probe else "trace-check", compare, same=False)
    check(
        len(checks) == m.WORLD and all(m._same(v, checks[0]) for v in checks),
        "different replay checks across ranks",
    )
    if probe:
        _ranks(checks, credited[0])
    return dict(step=step, checks=checks)


def _drive(t, packet, restore, save):
    """Internal sequence. The public boundary requires the real Trial and Bundle."""
    t._boundary("schedule", lambda: _schedule(t))
    start, width = t.spec["start"], t.spec["width"]
    unit = width * 16
    expected = cp.parent(t)
    parent = t.identity["checkpoint"]
    initial = cp.restore(t, restore, "parent", expected, parent)
    data = current = None

    def update(kind, offset, trace=None):
        nonlocal data, current
        at = t.schedule[offset - 1][0]
        if current != at.packet:
            data = None

            def open_packet():
                nonlocal data
                data, digest = packet(cp.name(at.packet))
                size = next(count for p, _, _, count in train.bundles() if p == at.packet)
                check(
                    digest == at.release
                    and data.x.shape == (16 * size, width)
                    and obs.Address.reviewed(data, t.releases, step=at.step, begin=at.begin) == at,
                    "different packet release or shape",
                )
                return digest

            t._boundary("packet", open_packet)
            current = at.packet
        i, matched = t.order.expect(at.step, trace is not None)
        check(matched == offset and m.EVENTS[i][0] == kind, "unexpected trial order")
        lr = t.recipe.lr(at.step, replay.TOKENS[at.step])
        for group in t.opt.param_groups:
            group["lr"] = lr
        metrics = t(
            t.net, t.opt, data, at.begin, width, 16, at.step, t.device, t.recipe, t.extra, trace
        )
        if offset > 2:
            return
        values = costs = None

        def observe():
            nonlocal values, costs
            row = t.order.events[i]
            check(
                row["lr"] == lr and m._same(row["scores"], {k: metrics[k] for k in m.SCALARS}),
                "changed repeat metrics",
            )
            if trace is not None:
                costs = trace.finish(t.net, t.opt, t.extra.teacher)
                _operators(execution.reduce_ops([costs]))
            values = _sample(t)
            return row["workers"][t.rank]["sample"]

        t._boundary("qualification-sample", observe)
        return metrics, values, costs

    probes = [update("probe", i) for i in (1, 2)]
    check(initial == cp.restore(t, restore, "parent", expected, parent), "changed parent metadata")
    first = update("credit", 1)
    checks = [_compare(t, start + 1, probes[0], first, probe=True)]
    meta, saved = cp.snapshot(t, save)
    measured = update("trace", 2, Trace(t.device))
    cp.restore(t, restore, "snapshot", meta, saved)
    second = update("credit", 2)
    checks.append(_compare(t, start + 2, probes[1], second, probe=True))
    trace_check = _compare(t, start + 2, measured, second, probe=False)
    parts = t._boundary("execution", lambda: measured[2], same=False)
    costs = execution.combine(parts, start + 2, measured[0], second[0])
    _operators(costs)
    _workers(costs, width, 16)
    trace_check["execution_canonical_sha256"] = m.digest(costs)
    for offset in range(3, 121):
        update("credit", offset)
    body = t.complete()
    audit = dict(
        plan=body["plan"],
        mode=t.mode,
        body_sha256=m.digest(body),
        parent_meta_sha256=initial,
        snapshot_meta=meta,
        restart=dict(
            start=start,
            world=m.WORLD,
            bucket_cap_mb=64,
            discarded_positions=2 * unit,
            credited_positions=2 * unit,
            updates=checks,
        ),
        trace_replay=trace_check,
        execution=costs,
        credited_positions=120 * unit,
        discarded_positions=3 * unit,
    )
    return body, audit


def run(trial, *, packet, restore, save):
    """Run one authorized disposable mode on this rank. See README for transport contracts."""
    check(type(trial) is Trial, "expected a paired worker trial")

    def preflight():
        names = [cp.name(p) for p, *_ in train.bundles()]
        check(
            trial.plan["kind"] == "worker"
            and set(trial.releases) == set(names)
            and all(pin(x) for x in trial.releases.values())
            and sha256("".join(trial.releases[n] for n in names).encode()).hexdigest()
            == train.INVENTORY
            and all(callable(f) for f in (packet, restore, save)),
            "missing verified inventory, worker or I/O",
        )
        return trial._tag

    def reviewed(name):
        bundle, actual = packet(name)
        check(type(bundle) is train.Bundle, "native reviewed Bundle required")
        return bundle, actual

    with trial._action():
        trial._boundary("controller", preflight)
        return _drive(trial, reviewed, restore, save)
