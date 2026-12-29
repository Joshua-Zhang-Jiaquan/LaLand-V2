"""Rehearse the trainer update and global objective on generated short sequences only."""

import argparse
from dataclasses import asdict
from datetime import timedelta
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

import architecture
import model
from data import check
from stream_cast import replay
from stream_cast.candidate import Research
from stream_cast.distributed import agree
from training import train
from transfer_qualify import fixture
from .adapter import Update

WORLD = 2
WIDTH = 256
BATCH = 8
KINDS = (*replay.CASES, "latent")


def pair(case):
    if case != "latent":
        a, b = replay.pair(case)
        return a, b, None
    cfg = architecture.preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        refinement="diffusion",
        rounds=2,
        teacher_dim=32,
        ce_chunk=13,
    )
    a, b = architecture.Model(cfg), Research(cfg)
    b.load_state_dict(a.state_dict(), strict=True)
    teacher = fixture.generated_teacher(torch.device("cpu"), model.tiny(True))
    return a, b, teacher


def recipe(case, cfg):
    return SimpleNamespace(
        seed=45,
        model="controls" if case == "control" else "research",
        architecture=asdict(cfg),
        policy=None,
        stream={str(WIDTH): [64, 2]},
        answer_norm=True,
        answer_weight=0.05,
        router_norm=True,
        router_weight=0.0,
        state_weight=0.01 if case == "latent" else 0.0,
    )


def one_case(case, rank):
    torch.manual_seed(25076 + rank)
    base, candidate, teacher = pair(case)
    settings = recipe(case, base.cfg)
    data = fixture.Generated(width=WIDTH, vocabulary=base.cfg.text_vocab)
    targets = fixture.SyntheticTargets(base.cfg, teacher)
    opts = [train.optimizer(m, False) for m in (base, candidate)]
    nets = [
        DDP(m, gradient_as_bucket_view=True, bucket_cap_mb=64, broadcast_buffers=False)
        for m in (base, candidate)
    ]
    paths = [Update(train.inputs, reuse=enable, cpu=True) for enable in (False, True)]
    replay.exact(base.state_dict(), candidate.state_dict(), "initial")
    check(agree(candidate.state_dict()), "initial synchronization")
    counts = []
    for step in range(1, 3):
        args = (
            data,
            (step - 1) * BATCH,
            WIDTH,
            BATCH,
            step,
            torch.device("cpu"),
            settings,
            targets,
            None,
        )
        summary = []
        for net, opt, path in zip(nets, opts, paths, strict=True):
            record = path.native(net, opt, *args)
            check(
                record["answer_count"] == 16
                and record["batch"] == BATCH
                and record["width"] == WIDTH
                and record["packed"] is None
                and path.visited == list(range(rank, BATCH, WORLD)),
                "wrong native update",
            )
            summary.append({k: v for k, v in record.items() if k not in ("seconds", "throughput")})
        check(
            all(
                torch.isfinite(torch.tensor(v)).all()
                for v in summary[0].values()
                if type(v) is float
            ),
            "nonfinite generated update",
        )
        replay.exact(*summary, "trainer metrics")
        check(teacher is None or summary[0]["state_loss"] > 0, "missing latent supervision")
        replay.exact(
            replay.gradients(base), replay.gradients(candidate), "synchronized clipped gradients"
        )
        replay.exact(base.state_dict(), candidate.state_dict(), "updated model")
        replay.exact(
            replay.adam(base, opts[0], step),
            replay.adam(candidate, opts[1], step),
            "updated optimizer",
        )
        check(
            agree(replay.gradients(candidate)) and agree(candidate.state_dict()),
            "divergent DDP state",
        )
        z = paths[1].observations
        check(
            len(z) == 4 and all(q.casts == q.backward == 1 and q.replay > 0 for q in z),
            "stale or unused row cast",
        )
        local = torch.tensor(
            [sum(q.forward for q in z), sum(q.replay for q in z), sum(q.casts for q in z)]
        )
        dist.all_reduce(local)
        counts.append(
            dict(forward_entries=int(local[0]), replay_entries=int(local[1]), casts=int(local[2]))
        )
    return dict(
        case=case,
        generated_teacher=case == "latent",
        matched_updates=counts,
        same_state_on_ranks=True,
        bitwise_model_and_optimizer=True,
    )


def rank_main(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=WORLD,
        init_method=(root / "group").as_uri(),
        timeout=timedelta(minutes=8),
    )
    try:
        data = [one_case(k, rank) for k in KINDS]
        dist.barrier()
        if rank == 0:
            (root / "checks").write_text(json.dumps(data, allow_nan=False))
    finally:
        dist.destroy_process_group()


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1
        and not dist.is_initialized(),
        "CPU only",
    )
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        mp.start_processes(rank_main, args=(root,), nprocs=WORLD, start_method="spawn")
        checks = json.loads((root / "checks").read_bytes())
    with args.out.open("x") as f:
        print(
            json.dumps(
                dict(
                    backend="gloo",
                    device="cpu",
                    world_size=WORLD,
                    torch=str(torch.__version__),
                    synthetic=True,
                    hardware_qualified=False,
                    checks=checks,
                    width=WIDTH,
                    batch=BATCH,
                    plain_positions=6 * WIDTH,
                    answer_tokens=16,
                    answer_tokens_per_rank=[16, 0],
                ),
                allow_nan=False,
                sort_keys=True,
                indent=2,
            ),
            file=f,
        )


if __name__ == "__main__":
    main()
