"""Two CPU ranks, generated inputs and a random frozen teacher. No trainer or dataset."""

from argparse import ArgumentParser
from contextlib import ExitStack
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
from confirmation_training.binding import bind
from cycle_two.replay import fixed_ddp
from outer_ddp.worker import Generated
from state_loop import recipe
from stream_c4.optimizer import gradient_digest, loss_record
from stream_update.adapter import CpuAutocast
from stream_update.state import fingerprint, state
from training import train
from window_gain import digest
from . import make, row_scope, MODES, require


def build(arm, mode, saved=None):
    torch.default_generator.manual_seed(42)
    net = make(arm, mode, "tiny").train()
    opt = train.optimizer(net, False)
    if saved is not None:
        weights, groups = torch.load(
            BytesIO(saved), map_location="cpu", weights_only=True
        )
        net.load_state_dict(weights, strict=True)
        opt.load_state_dict(groups)
    return (
        fixed_ddp(
            net, broadcast_buffers=False, gradient_as_bucket_view=True, bucket_cap_mb=64
        ),
        opt,
    )


def update(machine, teacher, cfg, mode, step):
    ddp, opt = machine
    net = ddp.module
    data = Generated(step)
    if step == 2:
        data.ids.reshape(4, -1, 8)[:, :, 1:] = 44
    data.mask = data.mask.bool()
    width = data.ids.shape[1]
    for g in opt.param_groups:
        g["lr"] = cfg.lr(step, step * 524288)
    conf = SimpleNamespace(**dict(vars(cfg), stream={str(width): [64, 2]}))
    device = torch.device("cpu")
    rank = dist.get_rank()
    rows, leases, chunks = [], [], []
    result = {}
    contexts = ExitStack()
    labels = train.Targets(net.cfg, teacher, None)
    require(
        not labels.labels
        and cfg.state_weight == 0.01
        and cfg.answer_weight == 0.05
        and cfg.answer_norm
        and not cfg.router_weight,
        "different supervision",
    )

    def inputs(bundle, begin, members, cursor, where, active):
        contexts.close()
        pos = rank + 2 * len(rows)
        require(
            getattr(net, "_lease", None) is None
            and members == [pos]
            and begin == 0
            and where == device
            and cursor == step
            and bundle is data
            and active is conf,
            "row boundary",
        )
        if rows:
            result["local"] = gradient_digest(net)
        xs, linked, seeds = train.inputs(bundle, begin, members, cursor, where, active)
        require(
            seeds == [42 + step * 64 + pos]
            and linked.tolist() == [pos == data.linked]
            and xs[-1].sum().item() == (11 if pos == data.linked else width),
            "misplaced targets",
        )
        leases.append(contexts.enter_context(row_scope(net)))
        return xs, linked, seeds

    def combine(out, linked, batch, policy, world):
        require(
            world == 2
            and batch == train.Batch(width, 4, 3, 11)
            and ddp.require_backward_grad_sync == bool(rows),
            "sync or denominator mismatch",
        )
        loss, chunk = train.combine(out, linked, batch, policy, world)
        scale = 0.05 / 11 if linked.item() else 0.95 / (3 * width)
        aux = out[3].detach().sum()
        expected = (out[0].detach().sum() * scale + 0.01 / 4 * aux) * 2
        require(
            aux.item() > 0 and torch.equal(loss.detach(), expected),
            "wrong global objective",
        )
        rows.append(fingerprint({str(k): v for k, v in enumerate((*out, loss, chunk))}))
        chunks.append(chunk)
        return loss, chunk

    def backward(*args):
        native = bind(
            train.backward, torch=CpuAutocast(), inputs=inputs, combine=combine
        )
        with contexts:
            totals = native(*args)
        require(
            getattr(net, "_lease", None) is None and len(rows) == len(leases) == 2,
            "expired row",
        )
        parts = train.gather((chunks[0] + chunks[1]).tolist())
        require(
            torch.equal(torch.tensor(parts, dtype=totals.dtype).sum(0), totals),
            "rank statistics",
        )
        result["totals"] = totals.tolist()
        result["pre_clip"] = gradient_digest(net)
        return totals

    logged = bind(train.update, backward=backward)(
        ddp, opt, data, 0, width, 4, step, device, conf, labels
    )
    plain, answer, _, latent, _ = result["totals"]
    value = 0.95 * plain / (3 * width) + 0.05 * answer / 11 + 0.01 * latent / 4
    require(
        logged["packed"] is None
        and logged["answer_count"] == 11
        and logged["state_loss"] == latent / 4
        and math.isclose(logged["objective"], value, rel_tol=1e-12),
        "wrong global row aggregation",
    )
    first = train.gather((result.pop("local"), rows))
    require(first[0][0] != first[1][0], "first backward unexpectedly synchronized")
    result["local_order"] = digest(first)
    result["post"] = state(net, opt, step, True)
    result["loss"] = loss_record(logged)
    if step == 2:
        require(
            logged["grad"] > 1 and result["pre_clip"] != result["post"]["gradients"],
            "inactive clipping",
        )
    require(
        all(p.grad is None and not p.requires_grad for p in teacher.parameters()),
        "teacher gradient",
    )
    for counts in leases:
        if mode in ("cast", "both"):
            require(
                counts.casts == counts.backward == 1
                and counts.bytes == 2 * net.cfg.text_vocab * net.cfg.embed_width,
                "lease not reused",
            )
        else:
            require(counts is None, "unexpected cast")
    return train.consensus(result)


def run(arm):
    require(
        dist.get_world_size() == 2
        and dist.get_backend() == "gloo"
        and torch.get_num_threads() == 1,
        "local DDP only",
    )
    cfg = recipe.Recipe(**recipe.design(arm))
    torch.default_generator.manual_seed(173)
    teacher = build_model(preset("tiny")).eval().requires_grad_(False)
    frozen = train.consensus(fingerprint(teacher.state_dict()))
    checks = {}
    for mode in MODES:
        machine = build(arm, mode)
        initial = state(machine[0].module, machine[1], 0, False)
        first = update(machine, teacher, cfg, mode, 1)
        statefile = BytesIO()
        torch.save((machine[0].module.state_dict(), machine[1].state_dict()), statefile)
        second = update(machine, teacher, cfg, mode, 2)
        del machine
        require(fingerprint(teacher.state_dict()) == frozen, "teacher mutation")
        if mode == "native":
            baseline = (initial, first, second)
            handoff = statefile.getvalue()
        require((initial, first, second) == baseline, "trajectory differs from native")
        reloads = [statefile.getvalue()]
        if mode != "native":
            reloads.append(handoff)
        for payload in reloads:
            machine = build(arm, mode, payload)
            require(
                state(machine[0].module, machine[1], 1, False)
                == dict(first["post"], gradients=None),
                "checkpoint restore",
            )
            require(
                update(machine, teacher, cfg, mode, 2) == second, "restart mismatch"
            )
            require(
                fingerprint(teacher.state_dict()) == frozen,
                "teacher mutation after reload",
            )
            del machine
        checks[mode] = dict(
            updates=[digest(first), digest(second)], reloads=len(reloads)
        )
    return dict(
        arm=arm,
        seed=42,
        teacher_seed=173,
        teacher=frozen,
        initial=digest(initial),
        modes=checks,
        widths=[256, 288],
        batch=4,
        backend="gloo",
        world=2,
        precision="CPU BF16 student, FP32 teacher",
        torch=str(torch.__version__),
        synthetic=True,
        statistics=[x["loss"] for x in (first, second)],
    )


def rank_main(rank, path, arm):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(path / "store").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=180),
    )
    try:
        result = train.consensus(run(arm))
        if rank == 0:
            (path / "summary.json").write_text(
                json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=recipe.ROSTER)
    arm = parser.parse_args().arm
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "hide accelerators for this local CPU check",
    )
    os.environ.update(
        GLOO_SOCKET_IFNAME="lo",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    with TemporaryDirectory() as folder:
        path = Path(folder).resolve(strict=True)
        torch.multiprocessing.spawn(rank_main, args=(path, arm), nprocs=2, join=True)
        print((path / "summary.json").read_text(), end="")


if __name__ == "__main__":
    main()
