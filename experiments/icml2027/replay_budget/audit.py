"""One-thread generated trajectories with a real active norm clip and weights-only restart."""

from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import gc
import json
from types import SimpleNamespace
from unittest.mock import patch

import torch

from confirmation_training.binding import bind
from cycle_four import campaign, replay
from decoder_layout import model as layout
from outer_clip.worker import Concentrated, euclidean
from outer_ddp import WIDTHS, visits
import stream_c4
from stream_c4 import audit as base
from stream_cast.candidate import require
from stream_cast.replay import adam, exact, gradients
from stream_joint.audit import CounterMode, _registration
from stream_outer.audit import _measure
from training import objective
import width_work

from . import inputs, make, observe, row_scope

CELLS = {
    "native": None,
    "joint": (False, False),
    "retain": (False, True),
    "bypass": (True, False),
    "combined": (True, True),
}


class _Rows(Concentrated):
    def get(self, index):
        ids, active = super().get(index)
        return ids, active.astype(bool)


def _machine(arm, cell):
    torch.default_generator.manual_seed(42)
    switches = CELLS[cell]
    net = (
        stream_c4.make(arm, "native", ce_chunk=13)
        if switches is None
        else make(arm, bypass=switches[0], retain=switches[1])
    )
    return net.train(), base.optimizer(net, False)


def _row(net, data, cfg, batch, step, index, totals):
    joint = hasattr(net, "_study")
    adapter = inputs if joint else objective.inputs
    row, flag, seeds = adapter(data, 0, [index], step, torch.device("cpu"), cfg)
    weight = row[-1].weight if joint else row[-1]
    require(
        weight.sum().item() == (11 if index == data.linked else batch.width)
        and seeds == [42 + 64 * step + index],
        "fixture drift",
    )
    if joint:
        for start in range(0, batch.width, 64):
            selection = row[-1][:, start // 32 : min(batch.width, start + 64) // 32]
            oracle = selection.weight.reshape(-1).nonzero().flatten()
            require(
                selection.offset == start and torch.equal(selection.index, oracle), "target order"
            )

    meter, matrix = CounterMode(net.cfg), base.Audit(net)
    native, project = net._segment, net._ce
    events = [[], []]

    def entry(*args):
        events[int(matrix.backward)].append(args[5])
        return native(*args)

    def ce(*args):
        meter.current["ce"] += 1
        return project(*args)

    with ExitStack() as stack:
        if joint:
            events = stack.enter_context(observe(net))
            stack.enter_context(patch.object(net, "_layout", meter.observe_layout))
        else:
            stack.enter_context(patch.object(net, "_segment", entry))
        stack.enter_context(patch.object(net, "_ce", ce))
        stack.enter_context(row_scope(net))
        lease = getattr(net, "_lease", None)
        stack.enter_context(_measure(net, matrix))
        stack.enter_context(meter)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            out = net(*row, segment=64, group=2, seeds=seeds)
            loss, stats = objective.combine(out, flag, batch, cfg, 1)
        meter.phase = "backward"
        matrix.backward = True
        loss.backward()
    require(
        layout._active.get() is None
        and getattr(net, "_lease", None) is None
        and getattr(net, "_trace", None) is None,
        "state escaped a row",
    )
    if joint:
        require(lease.payload is None and matrix.calls == [1, 0], "cast lifetime")
    bypass = joint and net._study[3]
    kind = ("bypass" if bypass else "nested") if joint else "original"
    observed = visits(batch.width, events, kind)
    cuts = list(range(0, batch.width, 64))
    extra = [] if bypass else cuts[:4:2]
    require(observed["offsets"] == sorted(cuts + extra), "changed segment replay")
    for i, (phase, calls) in enumerate(meter.calls.items()):
        del calls["views"]  # Joint input types are checked inside each segment.
        totals[phase].update(calls)
        totals[phase].update(
            segment=observed["counts"][phase + "_entries"],
            matrix=matrix.ops[i]["matrix"],
            casts=matrix.calls[i],
        )
    return (*row[:3], weight, flag, seeds, *(v.detach() for v in out), loss.detach(), stats)


def _update(pair, recipe, step, totals):
    net, opt = pair
    data, width = _Rows(step), WIDTHS[step - 1]
    batch = objective.Batch.from_rows(data.rows, width)
    cfg = SimpleNamespace(**dict(vars(recipe), stream={str(width): [64, 2]}))
    for group in opt.param_groups:
        group["lr"] = recipe.lr(step, replay.TOKENS[step])
    opt.zero_grad(set_to_none=True)
    rows = [_row(net, data, cfg, batch, step, i, totals) for i in range(4)]
    before = {k: v.clone() for k, v in gradients(net).items() if v is not None}
    norm = euclidean(before)
    require(norm.item() > 1, "inactive clipping")
    coefficient = 1.0 / (norm + 1e-6)
    actual = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    exact(norm, actual, "clip norm")
    clipped = {k: v * coefficient for k, v in before.items()}
    exact(clipped, {k: v for k, v in gradients(net).items() if v is not None}, "clipped gradients")
    opt.step()
    return dict(
        rows=rows,
        raw=before,
        norm=norm,
        clipped=clipped,
        model=deepcopy(net.state_dict()),
        adam=deepcopy(adam(net, opt, step)),
    )


def trajectory(arm, cell):
    recipe = campaign.Recipe(**campaign.design(arm))
    pair = _machine(arm, cell)
    totals = dict(forward=Counter(), backward=Counter())
    record = dict(initial=deepcopy(pair[0].state_dict()), registration=_registration(pair))
    record[1] = _update(pair, recipe, 1, totals)
    if cell != "native":
        restored = bind(base.restore, machine=_machine)(*pair, arm, cell)
        exact(record[1]["adam"], adam(*restored, 1), "resume optimizer")
        require(record["registration"] == _registration(restored), "registration drift")
        replay_totals = deepcopy(totals)
        resumed = _update(restored, recipe, 2, replay_totals)
    # Keep the original instance through an optimizer mutation. A new instance
    # alone would hide an invalid cache surviving the update.
    record[2] = _update(pair, recipe, 2, totals)
    if cell != "native":
        exact(record[2], resumed, "uninterrupted vs restarted")
        require(totals == replay_totals, "restart changed execution counts")
    return record, totals


def expected(arm, cell):
    """Independent integer accounting of both updates, including their singleton tail."""
    joint = cell != "native"
    bypass, retain = CELLS[cell] or (False, False)
    r = width_work.rates(arm, cpu=True)
    # Three plain and one 11-label row per step. Outer replay enters the first
    # segment of each complete two-segment group, including four sparse labels.
    work = width_work.phases(r, 4 * (256 + 288), 3 * (256 + 288) + 22, 16 * 64, 3 * 256 + 8)
    forward = work.pop("forward")
    if retain:
        del work["inner"]
    if bypass:
        del work["outer"]
    # Empty selected segments also project once. A 64-slot plain cut has five
    # CE calls. The singleton 32-slot tail has three.
    calls = width_work.calls(
        r.causal_layers,
        36,
        0 if bypass else 16,
        138,
        0 if bypass else 64,
        joint=joint,
        retain=retain,
    )
    for phase, items in calls.items():
        del items["views"]
        items["casts"] = int(phase == "forward") * 8 if joint else items["ce"]
        items["matrix"] = forward if phase == "forward" else sum(work.values())
    return calls


def check(arm):
    require(torch.get_num_threads() == 1, "single CPU thread required")
    reference, native = trajectory(arm, "native")
    require(native == expected(arm, "native"), "changed native work")
    results = {"native": native}
    for cell in ("joint", "retain", "bypass", "combined"):
        trial, work = trajectory(arm, cell)
        exact(reference, trial, arm + "/" + cell)
        require(work == expected(arm, cell), "changed " + cell + " work")
        results[cell] = work
        del trial
        gc.collect()
    steps = [
        dict(
            norm=reference[s]["norm"].item(),
            weights=base.signature(reference[s]["model"]),
            pre_clip=base.signature(reference[s]["raw"]),
            clipped=base.signature(reference[s]["clipped"]),
        )
        for s in (1, 2)
    ]
    return dict(steps=steps, work=results)


def main():
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {arm: check(arm) for arm in campaign.ROSTER}
    print(
        json.dumps(
            dict(torch=torch.__version__, cpu_bfloat16=result),
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
