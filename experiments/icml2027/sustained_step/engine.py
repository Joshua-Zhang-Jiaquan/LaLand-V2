"""One fresh D2 candidate, 120 consecutive synthetic updates, no restarts."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from math import isfinite
from types import SimpleNamespace

import torch
from torch import distributed as dist

from cycle_four import replay
from generated_device import audit, compare
from generated_device.build import build
from generated_device.capture import verify_selection
from generated_device.machine import devices, host_capacity, leader_write
from generated_device.trajectory import _metrics
from generated_step.rows import FIRST, LAST, SEED, Generated
from long_training import contract
from state_device import row_scope
from state_loop import recipe
from state_measure import _memory, digest
from state_observe import Clock, teacher_hash
from state_observe.timing import memory
from state_trial.update import _step
from stream_update.adapter import CpuAutocast
from training import train
from vocab_qualify.protocol import check
from .sections import Sections


def _ddp(ddp, sync):
    check(
        ddp.require_backward_grad_sync is sync and not ddp._has_rebuilt_buckets
        and ddp.gradient_as_bucket_view and ddp.find_unused_parameters
        and not ddp.broadcast_buffers and not ddp.static_graph
        and ddp.bucket_bytes_cap == 64 * 2**20 and ddp.process_group is dist.group.WORLD,
        "changed DDP policy",
    )


class _Rows:
    """Keep small input references for replay checks, never hidden states or gradients."""

    def __init__(self, data):
        self.data = data
        self.inputs = []

    @contextmanager
    def row(self, ddp, members, rows, linked, seeds, hidden):
        slot = len(self.inputs)
        member = dist.get_rank() + slot * dist.get_world_size()
        net = ddp.module
        _ddp(ddp, bool(slot))
        check(
            slot < 2 and members == [member]
            and seeds == [SEED + 64 * self.data.step + member]
            and rows[-1].row.seeds == tuple(seeds)
            and hidden.shape == (1, self.data.width, net.cfg.d_model)
            and hidden.device == rows[0].device and not hidden.requires_grad
            and (hidden.dtype == torch.float32 or (hidden.is_cuda and hidden.dtype == torch.bfloat16)),
            "changed serial row, seed or teacher",
        )
        with row_scope(net):
            yield
        _ddp(ddp, bool(slot))
        check(net._lease is None and not net._in_row, "escaped row lease")
        self.inputs.append((member, rows, linked))

    def verify(self):
        check(len(self.inputs) == 2, "incomplete update")
        for member, (ids, mask, t, plan), linked in self.inputs:
            x, y = map(torch.from_numpy, self.data.get(member))
            row = plan.row
            sparse = bool(y.any())
            check(
                torch.equal(ids[0].cpu(), x) and linked.tolist() == [sparse]
                and torch.equal(row.weight.flatten().cpu(), y.float() if sparse else torch.ones_like(y, dtype=torch.float32))
                and not mask.any() and (t == 1).all()
                and all(v._version == version for v, version in plan.originals)
                and row.weight._version == row.versions[0],
                "changed generated inputs",
            )
            verify_selection(row.index, row.versions[1], row.bounds, row.segment, y)
        self.inputs.clear()


def _snapshot(machine, count):
    """Match generated_device's FP32 framing, also at count 120. No preclip copy."""
    net, opt = machine.ddp.module, machine.opt
    weights = {f"parameter/{n}": p.detach() for n, p in net.named_parameters()}
    weights.update({f"buffer/{n}": b.detach().contiguous() for n, b in net.named_buffers()})
    names = {p: n for n, p in net.named_parameters() if p.requires_grad}
    groups = [
        dict(members=[names[p] for p in g["params"]],
             settings={k: v for k, v in g.items() if k != "params"})
        for g in opt.param_groups
    ]
    check(len(groups) == 2 and sorted(n for g in groups for n in g["members"]) == sorted(names.values()),
          "AdamW membership")
    moments = {}
    for p, name in names.items():
        for k in ("exp_avg", "exp_avg_sq", "step"):
            v = opt.state[p][k]
            check(v.shape == (() if k == "step" else p.shape), "moment geometry")
            moments[f"{k}/{name}"] = v.detach()
    return train.consensus(dict(
        count=count, groups=contract.digest(groups), trainable=len(names),
        weights=compare.fingerprint(weights), moments=compare.fingerprint(moments),
        clipped=compare.fingerprint(audit.gradients(net)),
    ))


def _worker(device, seconds, allocation):
    cap = seen = None
    if allocation is not None:
        cap = allocation["capacity"]
        free, total = torch.cuda.mem_get_info(device)
        stats = torch.cuda.memory_stats(device)
        try:
            busy = torch.cuda.utilization(device)
        except Exception:
            busy = None
        seen = memory(stats, free=free, total=total, capacity=cap, busy_percent=busy)
    return dict(rank=dist.get_rank(), seconds=seconds, capacity=cap, memory=seen)


def _fit(workers, allocation, slowest):
    check(len(workers) == (8 if allocation else 2)
          and slowest == max(w["seconds"] for w in workers), "wrong rank MAX")
    passed = True
    for rank, worker in enumerate(workers):
        check(worker["rank"] == rank and isfinite(worker["seconds"]) and worker["seconds"] > 0,
              "missing rank or invalid duration")
        if allocation is None:
            check(worker["memory"] is worker["capacity"] is None, "CPU telemetry")
            continue
        cap = allocation["capacity"]
        check(worker["capacity"] == cap, "wrong board capacity")
        reading = _memory(worker, cap)
        passed &= reading[2] * 1000 <= 947 * cap and reading[4] * 1000 < 968 * cap
    return passed


def _update(machine, device, cfg, clock, allocation, count, emit):
    tiny = device.type == "cpu"
    step = FIRST + count - 1
    data = Generated(step, tiny=tiny)
    w, b = data.width, 2 * dist.get_world_size()
    ddp, opt = machine.ddp, machine.opt
    _ddp(ddp, True)
    check(
        train.STEPS[step - 1][1:] == (131072, 16)
        and train.Batch.from_rows(data.rows, w) == train.Batch(w, b, 3 * b // 4, 16 if tiny else 256)
        and machine.candidate and len(opt.param_groups) == 2
        and all(g["fused"] is (not tiny) for g in opt.param_groups),
        "unexpected generated recipe or optimizer",
    )
    active = (SimpleNamespace(**dict(vars(cfg), stream={"256": [64, 2], "288": [64, 2]}))
              if tiny else cfg)
    lr = cfg.lr(step, replay.TOKENS[step])
    for g in opt.param_groups:
        g["lr"] = lr
    capture = _Rows(data)
    targets = train.Targets(ddp.module.cfg, machine.teacher, None)
    check(not targets.labels, "unexpected labels")
    if not tiny:
        torch.cuda.synchronize(device)
    timer = Sections(device) if 9 <= count <= 16 else None
    step_fn = _step if timer is None else timer.bind_step()
    raw, local, elapsed = step_fn(
        ddp, opt, data, 0, w, b, step, device, active, targets, None,
        capture=capture, clock=clock,
        reset=(lambda: None) if tiny else lambda: torch.cuda.reset_peak_memory_stats(device),
        synchronize=(lambda: None) if tiny else lambda: torch.cuda.synchronize(device),
        torch_api=CpuAutocast() if tiny else torch,
    )
    # _step has completed AdamW, synchronized the device, reduced FP64 MAX
    # seconds and marked the cumulative clock. Sample before any fingerprints.
    observed = train.gather((_worker(device, local, allocation), elapsed,
                             timer.finish() if timer is not None else None))
    workers = [item[0] for item in observed]
    if not _fit(workers, allocation, raw["seconds"]):
        leader_write(dist, lambda: emit(
            dict(event="memory-limit", step=step, count=count, workers=workers)))
        raise RuntimeError("generated update exceeded memory cap")
    _ddp(ddp, True)
    capture.verify()
    check(len(opt.state) == machine.initial["trainable"]
          and all(set(v) == {"exp_avg", "exp_avg_sq", "step"} for v in opt.state.values())
          and bool((torch.stack([v["step"] for v in opt.state.values()]) == count).all()),
          "AdamW did not advance exactly once")
    record = dict(
        step=step, count=count, data=train.consensus(data.digest()),
        metrics=_metrics(raw, lr, tiny), seconds=raw["seconds"], throughput=raw["throughput"],
        elapsed_ns=observed[0][1], workers=workers,
        sections=[row[2] for row in observed] if timer is not None else None,
        state=_snapshot(machine, count) if count in (1, 2, 120) else None,
    )
    leader_write(dist, lambda: emit(dict(event="update", **deepcopy(record))))
    return record


def execute(device, emit, *, _limit=120, arithmetic=None):
    """Only the generated two-rank CPU test may request a two-update prefix."""
    clock = Clock()
    check(
        callable(emit) and dist.is_initialized() and type(device) is torch.device
        and torch.get_default_device() == torch.device("cpu")
        and torch.get_default_dtype() == torch.float32 and torch.get_num_threads() == 1
        and torch.is_grad_enabled() and not torch.is_autocast_enabled(device.type)
        and type(_limit) is int and (FIRST, LAST, SEED) == (10883, 11002, 42),
        "unexpected group, seeds or defaults",
    )
    tiny = device.type == "cpu"
    world = dist.get_world_size()
    check(
        (tiny and device == torch.device("cpu") and world == 2
         and dist.get_backend() == "gloo" and _limit in (2, 120))
        or (device.type == "cuda" and world == 8 and dist.get_backend() == "nccl"
            and _limit == 120 and device.index == dist.get_rank() == torch.cuda.current_device()
            and torch.cuda.device_count() == 8
            and torch.cuda.current_stream(device) == torch.cuda.default_stream(device)),
        "expected two CPU ranks or one H100 node",
    )
    check((tiny and arithmetic is None) or (not tiny and type(arithmetic) is dict),
          "a hardware timing study requires its preverified arithmetic report")
    if not tiny:
        from sustained_protocol import prefix_check
        host_capacity()
    allocation = None if tiny else devices(device)
    cfg = recipe.Recipe(**recipe.design("D2", LAST, SEED))
    machine = build(device, True)
    start = dict(initial=machine.initial, teacher=machine.teacher_pin)
    if not tiny:
        prefix_check(arithmetic, dict(initial=start, torch=str(torch.__version__),
                                      allocation=allocation, settings=digest(asdict(cfg))),
                     0, train.gather)
    updates = []
    for i in range(1, _limit + 1):
        record = _update(machine, device, cfg, clock, allocation, i, emit)
        updates.append(record)
        if not tiny and i <= 2:
            prefix_check(arithmetic, record, i, train.gather)
    check(teacher_hash(machine.teacher) == start["teacher"], "teacher changed")
    del machine
    if not tiny:
        torch.cuda.synchronize(device)
    dist.barrier()
    report = dict(
        version="sustained-step-v1", synthetic=True, approved=False, credit_hours=0,
        backend=dist.get_backend(), world=world, width=256 if tiny else 131072,
        arm="D2", mode="state_device", seed=SEED, teacher_seed=SEED,
        teacher_source="fresh", torch=str(torch.__version__), settings=digest(asdict(cfg)),
        initial=start, updates=updates, workers=train.gather(clock.finish()), allocation=allocation,
    )
    train.consensus(digest(report))
    return report
