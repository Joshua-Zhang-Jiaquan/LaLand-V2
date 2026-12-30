"""Single-node, synthetic H100 checks. No scheduler, dataset or incoming model."""

from contextlib import nullcontext
from datetime import timedelta
from hashlib import sha256
import io
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from data import check
from confirmation_ops.matrix_meter import Meter
from confirmation_schedule import plan
from confirmation_schedule.runtime import OrderedBundle
from confirmation_training import runtime
from long_training import contract as c
from long_training.worker import primary
from staged_training.worker import local_check
from training import execution, train

from . import fixtures as f, oracle, protocol as p


def ratio(x, y, atol=p.REPLAY_ABS, rtol=p.REPLAY_REL):
    return float(((x.double() - y.double()).abs() / (atol + rtol * y.double().abs())).amax())


def vectors(model, opt, step, *, gradients=True):
    trainable = [t for t in model.parameters() if t.requires_grad]
    moments = [opt.state[t] for t in trainable]
    counts = torch.stack([m["step"].reshape(()) for m in moments])
    check(bool((counts == step).all()), "partial AdamW update")
    values = [f.parameters(model), counts.float().to(trainable[0].device)]
    values.extend(m[key].float().flatten() for m in moments for key in ("exp_avg", "exp_avg_sq"))
    state = torch.cat(values)
    check(bool(torch.isfinite(state).all()), "nonfinite parameters or moments")
    if not gradients:
        return state
    grad = torch.cat([t.grad.detach().float().flatten() for t in trainable])
    check(bool(torch.isfinite(grad).all()), "nonfinite derivative")
    return state, grad


def reference(local, clipped, norm):
    """Independent FP64 mean of the *unreduced* gradients and native clipping rule."""
    check(local.shape == (p.WORLD, clipped.numel()), "incomplete reference")
    mean = local.double().mean(0)
    expected = torch.linalg.vector_norm(mean)
    reference = mean * (1.0 / (expected + 1e-6)).clamp_max(1.0)
    return dict(
        local_spread=float((local.double() - mean).abs().max()),
        expected_norm=float(expected),
        native_norm=float(norm),
        clip_error=float((reference - clipped).abs().max()),
        tolerance_ratio=ratio(clipped, reference, p.GRAD_ABS, p.GRAD_REL),
    )


class Local:
    """Parameter hooks see local gradients before DDP bucket reduction."""

    def __init__(self, model):
        self.values = {}
        self.params = [x for x in model.parameters() if x.requires_grad]

        def capture(i, x):
            if i not in self.values:
                self.values[i] = x.detach().float().clone()
            else:
                self.values[i].add_(x.detach().float())

        self.hooks = [
            param.register_hook(lambda x, i=i: capture(i, x)) for i, param in enumerate(self.params)
        ]

    def finish(self):
        for hook in self.hooks:
            hook.remove()
        check(len(self.values) == len(self.params), "missing local derivative")
        return torch.cat([self.values[i].flatten() for i in range(len(self.params))])


def snapshot(model, opt, meta):
    buf = io.BytesIO()
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), meta=meta), buf)
    raw = buf.getvalue()
    check(0 < len(raw) <= 4 * 2**20, "unexpected synthetic checkpoint size")
    return raw


def restore(raw, expected, model, opt, recipe, meta):
    check(
        len(raw) <= 4 * 2**20 and sha256(raw).hexdigest() == expected,
        "scratch checkpoint changed",
    )
    ckpt = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    check(ckpt["meta"] == meta, "scratch identity")
    c.optimizer_boundaries(ckpt, model, opt, recipe, 1, c.TOKENS[1])
    model.load_state_dict(ckpt["model"], strict=True)
    opt.load_state_dict(ckpt["optimizer"])
    return f.tensor_id(vectors(model, opt, 1, gradients=False))


def restart_diff(old, new):
    return dict(
        parameters_and_moments=ratio(old[0], new[0]),
        gradients=ratio(old[1], new[1]),
        max_gradient_error=float((old[1] - new[1]).abs().max()),
    )


class Trial:
    def __init__(self, rank, device):
        self.rank, self.device = rank, device
        self.recipe, self.model, self.targets = f.models(device)
        self.schedule = plan.Schedule("confirmation", 42)
        self.view = OrderedBundle(self.schedule, 1, f.Generated(1))
        self.opt = train.optimizer(self.model, True)
        self.update = runtime.Update(self.schedule, rank)
        self.initial = f.tensor_id(f.parameters(self.model))
        self.dtypes = dtypes = []
        self.model.refiner.cells[0].qkv.register_forward_hook(
            lambda module, x, out: dtypes.append(str(out.dtype))
        )
        self.net = DDP(
            self.model,
            device_ids=[rank],
            bucket_cap_mb=64,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )

    def batch(self, i):
        step = p.CALLS[i]
        self.dtypes.clear()
        for g in self.opt.param_groups:
            g["lr"] = self.recipe.lr(step, c.TOKENS[step])
        first = Local(self.model) if i == 0 else None
        trace = execution.Trace(self.device) if i == 1 else None
        dist.barrier()
        torch.cuda.synchronize(self.device)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start = time.perf_counter()
        begin.record()
        with nullcontext() if trace or i == 3 else Meter() as meter:
            metrics = self.update(
                self.net,
                self.opt,
                self.view,
                (step - 1) * 32,
                p.WIDTH,
                32,
                step,
                self.device,
                self.recipe,
                self.targets,
                trace,
            )
        end.record()
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start

        def collect():
            matrices = None
            if trace:
                report = trace.finish(self.net, self.opt, self.targets.teacher)
                matrices = execution.reduce_ops([report])["total"]["matrix_flops"]
            state, grad = vectors(self.model, self.opt, step)
            info = dict(
                step=step,
                address=metrics["input_sha256"],
                bf16_calls=self.dtypes.count("torch.bfloat16"),
                projections=len(self.dtypes),
                teacher_frozen=not self.targets.teacher.training
                and all(
                    not t.requires_grad and t.grad is None
                    for t in self.targets.teacher.parameters()
                ),
                teacher_sha256=f.tensor_id(f.parameters(self.targets.teacher)),
                gradient_sha256=f.tensor_id(grad),
                state_sha256=f.tensor_id(state),
                gradient_norm=float(torch.linalg.vector_norm(grad)),
                cuda_ms=begin.elapsed_time(end),
                wall_seconds=elapsed,
                matrix_flops=matrices,
                retained_matrix_flops=None if meter is None else meter.total,
                loss={
                    k: metrics[k]
                    for k in ("objective", "denoise", "answers", "router", "state_loss", "grad")
                },
            )
            return info, (state, grad), first.finish() if first else None

        info, values, local = local_check(collect)
        if first:
            all_ranks = torch.empty((p.WORLD, local.numel()), device=self.device, dtype=local.dtype)
            dist.all_gather_into_tensor(all_ranks.flatten(), local.contiguous())
            info["reference"] = reference(all_ranks, values[1], metrics["grad"])
            info["local_sha256"] = f.tensor_id(local)
        return (
            info,
            values,
            {
                k: metrics[k]
                for k in (
                    "seconds",
                    "throughput",
                    "allocated_gib",
                    "reserved_gib",
                    "board_gib",
                    "peak_board_fraction",
                    "mean_board_fraction",
                    "mean_gpu_busy",
                )
            },
        )


def clock(start, device):
    torch.cuda.synchronize(device)
    t = torch.tensor(time.monotonic() - start, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    check(float(t) < p.DEADLINE, "smoke budget")
    return float(t)


def trial(rank, device, out, source, start):
    def inventory():
        prop = torch.cuda.get_device_properties(device)
        probes = [f.placement(label, step, rank, device) for label, step in p.CASES]
        return dict(
            rank=rank,
            device=prop.name,
            capability=[prop.major, prop.minor],
            total_bytes=prop.total_memory,
            probes=probes,
            batches=[],
        )

    row = local_check(inventory)
    clock(start, device)
    schedule = plan.receipt(plan.Schedule("confirmation", 42))
    meta = dict(**source, step=1, positions=p.POSITIONS, schedule=schedule)
    scratch = out / "generated-step1.pt"
    model = Trial(rank, device)
    row["initial_sha256"] = model.initial
    row["broadcast_sha256"] = f.tensor_id(f.parameters(model.model))
    records = []
    for i, step in enumerate(p.CALLS):
        clock(start, device)
        if i in (2, 3):
            del model
            model = Trial(rank, device)

            def reload():
                check(
                    scratch.is_file()
                    and scratch.resolve() == scratch
                    and scratch.stat().st_size == checkpoint["bytes"],
                    "unexpected restore location",
                )
                return restore(
                    scratch.read_bytes(),
                    checkpoint["sha256"],
                    model.model,
                    model.opt,
                    model.recipe,
                    meta,
                )

            row["restored_sha256" if i == 2 else "plain_restored_sha256"] = local_check(reload)
            if i == 3:
                primary(lambda: scratch.unlink())
        info, values, timing = model.batch(i)
        row["batches"].append(info)
        records.append(timing)
        if i == 0:

            def save():
                data = snapshot(model.model, model.opt, meta)
                with scratch.open("xb") as fp:
                    fp.write(data)
                    fp.flush()
                    os.fsync(fp.fileno())
                return dict(sha256=sha256(data).hexdigest(), bytes=len(data))

            checkpoint = primary(save)
        if i == 1:
            expected = values
        if i == 2:
            row["restart"] = restart_diff(expected, values)
            expected = values
        if i == 3:
            row["observer_effect"] = restart_diff(expected, values)
            del expected
    rows = train.gather(row)
    return dict(
        **source,
        world=p.WORLD,
        backend=dist.get_backend(),
        topology=f.topology(),
        calls=list(p.CALLS),
        schedule=schedule,
        checkpoint=checkpoint,
        workers=rows,
        measurements=records,
        wall_seconds=clock(start, device),
    )


def run(out, release_sha256):
    from .verify import publish

    start = time.monotonic()
    source = p.source(release_sha256, worker=True)
    oracle.guard()
    root = Path(__file__).resolve().parents[3]
    check(
        out.is_absolute()
        and out == out.resolve()
        and out.parent.is_dir()
        and not out.is_relative_to(root),
        "new external scratch directory required",
    )
    rank = int(os.environ["LOCAL_RANK"])
    check(
        int(os.environ["WORLD_SIZE"])
        == int(os.environ["LOCAL_WORLD_SIZE"])
        == torch.cuda.device_count()
        == p.WORLD
        and int(os.environ.get("GROUP_RANK", 0)) == 0
        and 0 <= rank == int(os.environ["RANK"]) < p.WORLD,
        "single eight-card node required",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank)
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability(rank) == (9, 0),
        "require H100 BF16",
    )
    torch.cuda.set_per_process_memory_fraction(0.35, rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        train.consensus(source)
        primary(lambda: out.mkdir(mode=0o700))
        proof = trial(rank, device, out, source, start)
        result = primary(lambda: publish(out, proof, release_sha256))
        dist.barrier()
        return result if rank == 0 else None
    finally:
        dist.destroy_process_group()
