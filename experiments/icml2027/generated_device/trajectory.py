"""Fixed two-update arithmetic diagnostic on generated inputs. Never a training job."""

from dataclasses import asdict
import gc
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import distributed as dist

from cycle_four import replay
from generated_step.rows import FIRST, LAST, SEED, Generated
from state_loop import recipe
from state_measure import SCALARS, digest
from state_observe import Clock, teacher_hash
from state_trial.update import _step
from stream_c4.optimizer import loss_record
from stream_update.adapter import CpuAutocast
from training import train
from vocab_qualify.protocol import check

from .audit import Witnesses, error, merge
from .build import build, save
from .machine import leader_write
from .capture import Capture
from .telemetry import read_board, summarize


def _release(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    dist.barrier()


def _metrics(raw, lr, tiny):
    metrics = loss_record(raw)
    check(
        metrics["width"] == (256 if tiny else 131072)
        and metrics["batch"] == (4 if tiny else 16)
        and metrics["answer_count"] == (16 if tiny else 256)
        and metrics["packed"] is None
        and metrics["state_loss"] > 0
        and metrics["grad"] > 0
        and metrics["lr"] == lr
        and all(math.isfinite(metrics[k]) for k in SCALARS)
        and math.isclose(
            metrics["objective"],
            0.95 * metrics["denoise"]
            + 0.05 * metrics["answers"]
            + 0.01 * metrics["state_loss"],
            rel_tol=1e-12,
        ),
        "unexpected generated objective",
    )
    return train.consensus(metrics)


def _update(machine, device, cfg, clock, auditor, step, store, prior):
    tiny = device.type == "cpu"
    data = Generated(step, tiny=tiny)
    w = data.width
    batch = 4 if tiny else 16
    meta = train.Batch.from_rows(data.rows, w)
    ddp, opt = machine.ddp, machine.opt
    net = ddp.module
    check(
        train.STEPS[step - 1][1:] == (131072, 16)
        and step in (FIRST, FIRST + 1)
        and not ddp._has_rebuilt_buckets
        and ddp.require_backward_grad_sync
        and meta == train.Batch(w, batch, 3 * batch // 4, 16 if tiny else 256),
        "wrong update geometry or DDP state",
    )
    active = (
        SimpleNamespace(**dict(vars(cfg), stream={"256": [64, 2], "288": [64, 2]}))
        if tiny
        else cfg
    )
    lr = cfg.lr(step, replay.TOKENS[step])
    for group in opt.param_groups:
        group["lr"] = lr
    capture = Capture(data, machine.candidate)
    targets = train.Targets(net.cfg, machine.teacher, None)
    check(not targets.labels, "unexpected evidence labels")
    if not tiny:
        torch.cuda.synchronize(device)
    raw, seconds, _ = _step(
        ddp,
        opt,
        data,
        0,
        w,
        batch,
        step,
        device,
        active,
        targets,
        None,
        capture=capture,
        clock=clock,
        reset=(
            (lambda: None)
            if tiny
            else lambda: torch.cuda.reset_peak_memory_stats(device)
        ),
        synchronize=(lambda: None) if tiny else lambda: torch.cuda.synchronize(device),
        torch_api=CpuAutocast() if tiny else torch,
    )
    # This is a deliberately instrumented step. Do not use it as a speed profile.
    readings = None
    if not tiny:
        rows = train.gather(dict(read_board(device), seconds=seconds))
        peaks = summarize(rows, raw["seconds"])
        readings = dict(rows=rows, peaks=peaks)
        if not peaks["passed"]:
            # Every rank has the same board observations. Preserve the reason
            # before teacher hashing or any multi-GiB scratch comparisons.
            return None, None, readings
    check(
        not ddp._has_rebuilt_buckets
        and ddp.require_backward_grad_sync
        and teacher_hash(machine.teacher) == machine.teacher_pin,
        "DDP bucket layout or frozen teacher changed",
    )
    metrics = _metrics(raw, lr, tiny)
    inputs = train.gather(capture.verify())
    state, local, bounds = auditor.observe(
        net, opt, step - FIRST + 1, capture.snapshots, store=store, prior=tuple(prior)
    )
    identity = dict(
        step=step,
        data=data.digest(),
        inputs=inputs,
        groups=state["groups"],
        count=state["count"],
    )
    record = dict(identity=identity, metrics=metrics, local=local, state=state)
    comparisons = {}
    for name, ref in prior.items():
        check(
            ref["identity"] == identity,
            "row inputs, targets or optimizer binding changed",
        )
        scalar = error(ref["metrics"], metrics)
        tensor = bounds[name]
        result = merge([scalar, tensor])
        check(result["exact"] == (record == ref), "cross-rank digest mismatch")
        comparisons[name] = dict(**result, tensors=tensor, scalars=scalar)
    return record, comparisons, readings


def _run(device, directory, clock, emit):
    """Use one new non-reused private scratch path shared by this node's ranks."""
    tiny = device.type == "cpu"
    cfg = recipe.Recipe(**recipe.design("D2", LAST, SEED))
    root = Path(directory)
    local = root / str(dist.get_rank())
    local.mkdir(mode=0o700)
    auditor = Witnesses(local, dist.get_rank())
    timings = []
    records = {}
    comparisons = {}
    start = None

    def one(machine, name, step, store, *prior):
        r, b, t = _update(
            machine,
            device,
            cfg,
            clock,
            auditor,
            step,
            store,
            {k: records[k] for k in prior},
        )
        if t is not None and not t["peaks"]["passed"]:
            leader_write(dist, lambda: emit(dict(event="memory-limit", name=name, **t)))
            raise RuntimeError("generated update exceeded board margin")
        records[name] = r
        comparisons.update({f"{name}_vs_{key}": v for key, v in b.items()})
        if t is not None:
            timings.append(dict(name=name, **t))
        leader_write(dist, lambda: emit(dict(
            event=name,
            objective=r["metrics"]["objective"],
            paired=b,
            peaks=None if t is None else t["peaks"],
        )))

    for prefix in ("n", "c"):
        candidate = prefix == "c"
        session = root / prefix
        if dist.get_rank() == 0:
            session.mkdir(mode=0o700)
        dist.barrier()
        machine = build(device, candidate)
        here = dict(initial=machine.initial, teacher=machine.teacher_pin)
        if start is None:
            start = here
        check(here == start, "mismatched initialization or frozen teacher")
        first, second = prefix + "1", prefix + "2"
        one(
            machine,
            first,
            FIRST,
            None if candidate else first,
            *(("n1",) if candidate else ()),
        )
        save(machine, session)
        one(machine, second, FIRST + 1, second, *(("n2",) if candidate else ()))
        del machine
        _release(device)
        machine = build(device, candidate, session)
        saved = {
            k: v
            for k, v in records[first]["state"].items()
            if k not in ("preclip", "clipped")
        }
        check(
            machine.teacher_pin == start["teacher"] and machine.initial == saved,
            "mismatched teacher, parameters, nonpersistent buffers, AdamW state or counters after restart",
        )
        one(
            machine,
            prefix + "r",
            FIRST + 1,
            None,
            *(("n2", "c2") if candidate else ("n2",)),
        )
        del machine
        _release(device)
        if dist.get_rank() == 0:
            (session / "update-one.pt").unlink()
        dist.barrier()
    check(
        tuple(records) == ("n1", "n2", "nr", "c1", "c2", "cr")
        and set(comparisons)
        == {"nr_vs_n2", "c1_vs_n1", "c2_vs_n2", "cr_vs_n2", "cr_vs_c2"},
        "missing paired trajectory",
    )
    report = dict(
        version="generated-device-v1",
        synthetic=True,
        approved=False,
        credit_hours=0,
        backend=dist.get_backend(),
        world=dist.get_world_size(),
        width=256 if tiny else 131072,
        arm="D2",
        seed=SEED,
        teacher_seed=SEED,
        teacher_source="fresh",
        optimizer_counts=[1, 2, 2] * 2,
        steps=[FIRST, FIRST + 1, FIRST + 1] * 2,
        torch=str(torch.__version__),
        passed=all(x["passed"] for x in comparisons.values()),
        exact=all(x["exact"] for x in comparisons.values()),
        settings=digest(asdict(cfg)),
        initial=start,
        updates=records,
        comparisons=comparisons,
        instrumented=timings,
    )
    return train.consensus(report)


def run(device, *, emit=lambda item: None):
    """Run only inside a caller-owned two-rank CPU or eight-rank H100 process group."""
    clock = Clock()
    check(
        dist.is_initialized()
        and torch.get_default_device() == torch.device("cpu")
        and torch.get_default_dtype() == torch.float32
        and torch.is_grad_enabled()
        and torch.get_num_threads() == 1
        and not torch.is_autocast_enabled(device.type),
        "unexpected defaults or group",
    )
    tiny = device.type == "cpu"
    check(
        (
            tiny
            and device == torch.device("cpu")
            and dist.get_backend() == "gloo"
            and dist.get_world_size() == 2
        )
        or (
            device.type == "cuda"
            and dist.get_backend() == "nccl"
            and dist.get_world_size() == 8
            and device.index == dist.get_rank() == torch.cuda.current_device()
            and torch.cuda.device_count() == 8
            and torch.cuda.current_stream(device) == torch.cuda.default_stream(device)
            and "H100" in torch.cuda.get_device_name(device)
            and torch.cuda.get_device_capability(device) == (9, 0)
            and torch.cuda.is_bf16_supported(including_emulation=False)
        ),
        "requires the generated CPU pair or one H100 node",
    )
    if not tiny:
        from .machine import devices, capacity

        capacity()
        allocation = devices(device)
    with TemporaryDirectory(dir="/tmp", prefix="generated-d2-") as scratch:
        directory = train.gather(scratch)[0]
        check(
            Path(directory).resolve() == Path(directory)
            and Path(directory).is_dir()
            and (Path(directory).stat().st_mode & 0o777) == 0o700,
            "unshared or unsafe scratch path",
        )
        report = _run(device, directory, clock, emit)
        dist.barrier()
    if not tiny:
        report["workers"] = train.gather(clock.finish())
        report["allocation"] = allocation
    return report
