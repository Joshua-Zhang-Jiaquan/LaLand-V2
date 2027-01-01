"""Two disposable CPU D2 updates and an in-memory restart. No training credit."""

import argparse
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from io import BytesIO
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import distributed as dist

from architecture import build_model, preset
from cycle_four import replay
from state_device import Candidate, row_scope
from state_loop import model, recipe
from state_measure import SCALARS, digest
from state_observe import Clock, teacher_hash
from state_observe.commitments import _model_hash
from state_trial.update import _step
from stream_c4.optimizer import loss_record
from stream_cast.candidate import require
from stream_update.adapter import CpuAutocast
from stream_update.state import fingerprint, state
from training import train
from .rows import FIRST, LAST, SEED, Generated

CPU = torch.device("cpu")
STEPS = (FIRST, FIRST + 1)
MODES = ("native", "candidate")
WIDTH = 256
ARM = "D2"


def compare(native, candidate):
    """Check every entry of two nonempty named inventories of finite CPU FP32 tensors."""
    require(
        type(native) is type(candidate) is dict
        and native
        and native.keys() == candidate.keys(),
        "different tensor inventory",
    )
    absolute = fraction = 0.0
    for key, a in native.items():
        b = candidate[key]
        require(
            type(key) is str
            and key
            and all(
                isinstance(x, torch.Tensor)
                and x.device == CPU
                and x.dtype == torch.float32
                and x.layout == torch.strided
                and x.numel()
                and torch.isfinite(x).all()
                for x in (a, b)
            )
            and a.shape == b.shape,
            "expected matching finite CPU FP32 tensors",
        )
        x, y = a.detach().double(), b.detach().double()
        delta = (x - y).abs()
        limit = (0.002 * torch.maximum(x.abs(), y.abs())).clamp_min(1e-5)
        absolute = max(absolute, delta.max().item())
        fraction = max(fraction, (delta / limit).max().item())
        require(fraction <= 1.0, f"tensor tolerance exceeded for {key}")
    return dict(
        max_abs=absolute,
        max_fraction=fraction,
        exact=fingerprint(native) == fingerprint(candidate),
    )


def _state(net, opt, count, gradients):
    # The standard state() also verifies every AdamW counter, order and tensor shape.
    result = state(net, opt, count, gradients)
    result["model"] = _model_hash(net, result["model"])
    return result


def _build(mode, saved=None):
    require(mode in MODES, "unknown mode")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(SEED)
        teacher = build_model(preset("tiny")).eval().requires_grad_(False)
        torch.default_generator.manual_seed(SEED)
        net = (
            model.make(ARM, "tiny")
            if mode == "native"
            else Candidate(
                arm=ARM, size="tiny", width=WIDTH, device=CPU, mode="cpu_mirror"
            ).make()
        ).train()
    opt = train.optimizer(net, False)
    frozen = train.consensus(teacher_hash(teacher))
    if saved is not None:
        weights, groups = torch.load(
            BytesIO(saved), map_location=CPU, weights_only=True
        )
        net.load_state_dict(weights, strict=True)
        opt.load_state_dict(groups)
    # Check every rank before DDP can overwrite a divergent local initialization.
    initial = train.consensus(_state(net, opt, int(saved is not None), False))
    ddp = replay.fixed_ddp(
        net, broadcast_buffers=False, gradient_as_bucket_view=True, bucket_cap_mb=64
    )
    return ddp, opt, teacher, frozen, initial


def _gradients(net):
    return {
        name: p.grad.detach().clone()
        for name, p in net.named_parameters()
        if p.requires_grad
    }


class _Capture:
    """Observe both backwards inside the original no_sync and synchronized contexts."""

    def __init__(self, data):
        self.data = data
        self.rows = []
        self.gradients = []

    @contextmanager
    def row(self, ddp, members, rows, linked, seeds, hidden):
        slot = len(self.rows)
        index = dist.get_rank() + 2 * slot
        net = ddp.module
        candidate = hasattr(net, "_candidate")
        ids, mask, t, weights = rows
        weight = weights.row.weight if candidate else weights
        source, labels = self.data.get(index)
        expected = (
            torch.from_numpy(labels)
            if labels.any()
            else torch.ones(WIDTH, dtype=torch.bool)
        )
        require(
            slot < 2
            and members == [index]
            and ddp.require_backward_grad_sync is bool(slot)
            and seeds == [SEED + 64 * self.data.step + index]
            and linked.tolist() == [bool(labels.any())]
            and torch.equal(ids[0], torch.from_numpy(source))
            and torch.equal(weight.flatten(), expected.float())
            and not mask.any()
            and (t == 1).all()
            and hidden.shape == (1, WIDTH, net.cfg.d_model)
            and hidden.dtype == torch.float32
            and not hidden.requires_grad,
            "wrong serial input, target or synchronization",
        )
        inputs = fingerprint(
            dict(ids=ids, mask=mask, t=t, weight=weight, teacher=hidden)
        )
        with row_scope(net) if candidate else nullcontext():
            yield
        require(
            ddp.require_backward_grad_sync is bool(slot)
            and getattr(net, "_lease", None) is None
            and not getattr(net, "_in_row", False)
            and all((p.grad is not None) == p.requires_grad for p in net.parameters()),
            "incomplete backward or leaked row scope",
        )
        self.rows.append(
            dict(index=index, seed=seeds[0], sync=bool(slot), inputs=inputs)
        )
        self.gradients.append(_gradients(net))


def _snapshot(net, opt, capture):
    tensors = {}
    for phase, values in (
        ("local", capture.gradients[0]),
        ("preclip", capture.gradients[1]),
        ("gradients", _gradients(net)),
    ):
        tensors.update({f"{phase}/{name}": v for name, v in values.items()})
    for name, item in net.named_buffers():
        tensors[f"buffers/{name}"] = item.detach().clone()
    for name, p in net.named_parameters():
        tensors[f"parameters/{name}"] = p.detach().clone()
        if p.requires_grad:
            for key in ("exp_avg", "exp_avg_sq"):
                tensors[f"{key}/{name}"] = opt.state[p][key].detach().clone()
    return tensors


def _update(machine, cfg, step):
    ddp, opt, teacher, frozen, _ = machine
    net = ddp.module
    data = Generated(step, tiny=True)
    require(
        step in STEPS
        and train.STEPS[step - 1][1:] == (131072, 16)
        and data.width == WIDTH
        and train.Batch.from_rows(data.rows, WIDTH) == train.Batch(WIDTH, 4, 3, 16)
        and net.cfg == model.preset(ARM, "tiny")
        and not ddp._has_rebuilt_buckets,
        "unexpected D2 fixture",
    )
    lr = cfg.lr(step, replay.TOKENS[step])
    for group in opt.param_groups:
        group["lr"] = lr
    active = SimpleNamespace(**dict(vars(cfg), stream={"256": [64, 2], "288": [64, 2]}))
    capture = _Capture(data)
    targets = train.Targets(net.cfg, teacher, None)
    require(not targets.labels, "synthetic rows have no retrieval labels")
    # Exercise the original FP64 MAX collective with deterministic clock inputs.
    clock = Clock(monotonic_ns=iter((0, 1, 1001, 2001)).__next__, unix_ns=lambda: 1)
    raw, _, _ = _step(
        ddp,
        opt,
        data,
        0,
        WIDTH,
        4,
        step,
        CPU,
        active,
        targets,
        None,
        capture=capture,
        clock=clock,
        reset=lambda: None,
        synchronize=lambda: None,
        torch_api=CpuAutocast(),
    )
    metrics = loss_record(raw)
    require(
        len(capture.rows) == 2
        and not ddp._has_rebuilt_buckets
        and ddp.require_backward_grad_sync
        and teacher_hash(teacher) == frozen
        and metrics["answer_count"] == 16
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
        "unexpected objective, teacher or DDP state",
    )
    post = _state(net, opt, step - FIRST + 1, True)
    shared = train.consensus(
        dict(**post, preclip=fingerprint(capture.gradients[1]), scalars=digest(metrics))
    )
    ranks = train.gather(
        dict(
            **shared,
            rank=dist.get_rank(),
            rows=capture.rows,
            local=fingerprint(capture.gradients[0]),
        )
    )
    require(ranks[0]["local"] != ranks[1]["local"], "first row already synchronized")
    report = dict(step=step, lr=lr, data=data.digest(), ranks=ranks, metrics=metrics)
    return report, post, _snapshot(net, opt, capture)


def _trajectory(mode, cfg):
    machine = _build(mode)
    _, _, _, frozen, initial = machine
    first, saved, left = _update(machine, cfg, FIRST)
    buf = BytesIO()
    torch.save((machine[0].module.state_dict(), machine[1].state_dict()), buf)
    second, _, right = _update(machine, cfg, FIRST + 1)
    del machine

    restored = _build(mode, buf.getvalue())
    require(
        restored[3] == frozen and restored[4] == dict(saved, gradients=None),
        "restored model, teacher or AdamW differs",
    )
    repeated, _, _ = _update(restored, cfg, FIRST + 1)
    require(repeated == second, "restart did not exactly reproduce update two")
    return dict(
        initial=digest(initial),
        teacher=frozen,
        updates=[first, second],
        restart=repeated,
    ), (left, right)


def _comparison(a, b, left, right):
    require(
        a["step"] == b["step"]
        and a["lr"] == b["lr"]
        and a["data"] == b["data"]
        and all(
            all(
                r[k] == s[k]
                for k in ("rank", "rows", "groups", "step", "parameter_tensors")
            )
            for r, s in zip(a["ranks"], b["ranks"], strict=True)
        ),
        "changed input, seed, teacher target or optimizer binding",
    )
    for key in ("answer_count", "width", "batch", "packed", "lr"):
        require(a["metrics"][key] == b["metrics"][key], "changed update geometry")
    local = compare(left, right)
    for key in SCALARS:
        x, y = a["metrics"][key], b["metrics"][key]
        error = abs(x - y)
        ratio = error / max(1e-5, 0.002 * max(abs(x), abs(y)))
        require(ratio <= 1, f"scalar tolerance exceeded for {key}")
        local["max_abs"] = max(local["max_abs"], error)
        local["max_fraction"] = max(local["max_fraction"], ratio)
    both = train.gather(local)
    return dict(
        step=a["step"],
        max_abs=max(r["max_abs"] for r in both),
        max_fraction=max(r["max_fraction"] for r in both),
        exact=a == b and all(r["exact"] for r in both),
    )


def _cpu():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_default_device() == CPU
        and torch.get_default_dtype() == torch.float32
        and torch.get_num_threads() == 1
        and torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cpu"),
        "expected a single CPU thread, hidden accelerators and FP32 defaults",
    )


def run():
    """Run on both members of a caller-owned two-rank Gloo group. Return the same JSON data."""
    _cpu()
    require(
        dist.is_initialized()
        and dist.get_world_size() == 2
        and dist.get_backend() == "gloo",
        "two CPU Gloo ranks required",
    )
    cfg = recipe.Recipe(**recipe.design(ARM, LAST, SEED))
    native, left = _trajectory("native", cfg)
    candidate, right = _trajectory("candidate", cfg)
    require(
        native["initial"] == candidate["initial"]
        and native["teacher"] == candidate["teacher"],
        "different initial student or teacher",
    )
    checks = [
        _comparison(a, b, x, y)
        for a, b, x, y in zip(
            native["updates"], candidate["updates"], left, right, strict=True
        )
    ]
    return train.consensus(
        dict(
            version="generated-step-v1",
            synthetic=True,
            approved=False,
            arm=ARM,
            seed=SEED,
            teacher_seed=SEED,
            world=2,
            backend="gloo",
            width=WIDTH,
            batch=4,
            steps=list(STEPS),
            torch=str(torch.__version__),
            modes=dict(native=native, candidate=candidate),
            comparisons=checks,
        )
    )


def _rank(rank, store, result):
    # Gloo may print connection notices to stdout. Keep them off the JSON channel.
    os.dup2(2, 1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _cpu()
    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        report = run()
        if rank == 0:
            result.value = json.dumps(
                report, sort_keys=True, indent=2, allow_nan=False
            ).encode()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    argparse.ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    _cpu()
    require(not dist.is_initialized(), "use run() inside an existing two-rank group")
    os.environ.update(
        GLOO_SOCKET_IFNAME="lo",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    result = torch.multiprocessing.get_context("spawn").RawArray("c", 1 << 18)
    with TemporaryDirectory() as directory:
        store = (Path(directory).resolve() / "rendezvous").as_uri()
        torch.multiprocessing.spawn(_rank, args=(store, result), nprocs=2, join=True)
    require(result.value, "missing paired CPU summary")
    print(result.value.decode())


if __name__ == "__main__":
    main()
