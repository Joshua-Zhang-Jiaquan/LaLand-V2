"""Generated two-rank CPU replay. Every device step at width 288 starts from a checkpoint."""

from io import BytesIO
from types import CodeType, SimpleNamespace

import torch

from confirmation_training.binding import bind
from state_empty.distributed import _check
from state_joint.distributed import _Rows
from state_speed import distributed as reference
from stream_cast.candidate import require
from . import Candidate, row_scope

_native = reference.original
_build = _native.build


def _machine(arm, width, saved=None):
    require((width, saved is None) in ((256, True), (288, False)), "wrong restart boundary")
    request = Candidate(
        arm=arm, width=width, size="tiny", device=torch.device("cpu"), mode="cpu_mirror"
    )

    def make(name, mode, size):
        require((name, mode, size) == (arm, "both", "tiny"), "wrong generated student")
        return request.make()

    # Keep native seeding, registration, strict model load, AdamW load and DDP options.
    return bind(_build, make=make)(arm, "both", saved)


def _snapshot(machine):
    buf = BytesIO()
    torch.save((machine[0].module.state_dict(), machine[1].state_dict()), buf)
    return buf.getvalue()


def _restore(arm, payload, expected):
    machine = _machine(arm, 288, payload)
    require(
        _native.state(machine[0].module, machine[1], 1, False) == dict(expected, gradients=None),
        "checkpoint restore",
    )
    return machine


def _adapter(request, step):
    require(
        type(request) is Candidate
        and request.mode == "cpu_mirror"
        and (step, request.width) in ((1, 256), (2, 288)),
        "wrong generated cursor",
    )
    cfg = _native.recipe.Recipe(**_native.recipe.design(request.arm))
    single = dict(vars(cfg), stream={str(request.width): [64, 2]})

    def plan(bundle, begin, members, cursor, where, active):
        # The original harness builds a one-width stream map at every step.
        # Validate it before adding the other key for the tiny planner alone.
        require(
            type(active) is SimpleNamespace
            and cursor == step
            and type(bundle) is _native.Generated
            and bundle.ids.shape == (4, request.width)
            and vars(active) == single
            and _native.digest(vars(active)) == _native.digest(single),
            "changed generated recipe or row",
        )
        both = SimpleNamespace(**dict(vars(active), stream={"256": [64, 2], "288": [64, 2]}))
        return request.inputs(bundle, begin, members, cursor, where, both)

    bridge = _Rows()
    dense = bind(_Rows.dense, inputs=plan).__get__(bridge)
    trainer = SimpleNamespace(**dict(vars(_native.train), inputs=dense))
    update = bind(_native.update, train=trainer, bind=bridge.connect)
    # row_scope is referenced only inside the nested inputs hook. Set it on
    # the private function copy, leaving all native module globals intact.
    nested = [x for x in update.__code__.co_consts if type(x) is CodeType and x.co_name == "inputs"]
    require(
        update.__globals__ is not _native.update.__globals__
        and update.__globals__["row_scope"] is _native.row_scope
        and len(nested) == 1
        and "row_scope" in nested[0].co_names,
        "changed native row scope",
    )
    update.__globals__["row_scope"] = row_scope
    return update, bridge


def _step(machine, teacher, cfg, step, frozen):
    net = machine[0].module
    update, bridge = _adapter(net._candidate, step)
    before = net.witness.copy()
    result = update(machine, teacher, cfg, "both", step)
    require(bridge.pending is None and bridge.used == 2, "missing checked rows")
    _check(net.witness - before, step, _native.dist.get_rank())
    require(_native.fingerprint(teacher.state_dict()) == frozen, "teacher mutation")
    return result


def run(arm):
    # Retain the entire native uninterrupted trajectory and its own restart.
    records = []

    def capture(machine, teacher, cfg, mode, step):
        require(
            mode == "native" and len(records) < 3 and step == (1, 2, 2)[len(records)],
            "changed control",
        )
        result = _native.update(machine, teacher, cfg, mode, step)
        records.append((result, teacher, cfg, _snapshot(machine) if step == 1 else None))
        return result

    report = bind(_native.run, MODES=("native",), update=capture)(arm)
    require(len(records) == 3 and records[1][0] == records[2][0], "missing native restart")
    first, teacher, cfg, handoff = records[0]
    expected = records[1][0]
    machine = _machine(arm, 256)
    initial = _native.state(machine[0].module, machine[1], 0, False)
    require(_native.digest(initial) == report["initial"], "initial state differs")
    own = _step(machine, teacher, cfg, 1, report["teacher"])
    require(own == first, "first device update differs")
    saved = _snapshot(machine)
    del machine

    restarts = {}
    for origin, payload in (("state_device", saved), ("native", handoff)):
        machine = _restore(arm, payload, first["post"])
        result = _step(machine, teacher, cfg, 2, report["teacher"])
        require(result == expected, f"restart from {origin} differs")
        restarts[origin] = _native.digest(result)
        del machine

    # Compare actual update records against the frozen controls before
    # recording the different path used to produce the second fingerprint.
    report["modes"]["both"] = dict(
        updates=[_native.digest(own), restarts["state_device"]], reloads=len(restarts)
    )
    verified = reference._compare(arm, report)
    modes = verified["modes"]
    modes["state_device"] = modes.pop("state_speed")
    verified["uninterrupted"] = dict(native=True, state_device=False)
    verified["fresh_device_288_from_256"] = restarts
    return verified


def rank_main(rank, path, arm):
    bind(_native.rank_main, run=run)(rank, path, arm)


if __name__ == "__main__":
    bind(_native.main, rank_main=rank_main)()
