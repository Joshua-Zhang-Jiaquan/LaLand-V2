"""Two generated CPU ranks. Compare native lexical routing and one plan per streamed row."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import timedelta
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

import architecture
from confirmation_training.binding import bind
from data import check
from long_training.contract import digest
from stream_update.adapter import CpuAutocast
from stream_update.cpu import BATCH, WIDTH, WORLD, recipe
from stream_update.evidence import SCORES, loss_digest
from stream_update.state import fingerprint, state
from training import train
from transfer_qualify import fixture
from .runtime import Research

SEGMENT = 64
GROUP = 2
ROWS = BATCH // WORLD
SEED = 25076


def _update(net, opt, data, settings, step):
    """Keep the trainer's backward, global normalization, clipping and AdamW intact."""
    rank = dist.get_rank()
    start = (step - 1) * BATCH
    targets = fixture.SyntheticTargets(net.module.cfg, None)
    planned = isinstance(net.module, Research)
    inputs, grads, plans = [], [], []
    labels = 0

    def generated(bundle, indices, rows, seeds):
        nonlocal labels
        j = rank + len(inputs) * WORLD
        check(
            indices == [start + j] and seeds == [settings.seed + 64 * step + j],
            "unexpected placement or corruption seed",
        )
        labels += sum(b - a for a, b in bundle.rows[start + j]["answers"])
        inputs.append(fingerprint(dict(zip(("ids", "mask", "t", "weight"), rows, strict=True))))
        return targets(bundle, indices, rows, seeds)

    @contextmanager
    def section(trace, phase):
        # The trace=None sections in train.backward ordinarily return nullcontext().
        # Open after entering DDP no_sync, then detach the plan immediately after backward.
        check(trace is None, "unexpected trace")
        if phase == "forward":
            check(len(inputs) == len(grads) + 1, "missing or duplicate forward")
            check(net.require_backward_grad_sync == (len(inputs) == ROWS), "wrong DDP sync")
            if planned:
                check(net.module._route is None, "stale route")
                plans.append(row.enter_context(net.module.route_row()))
        yield
        if phase == "backward":
            row.close()
            if planned:
                check(net.module._route is None and len(plans) == len(inputs), "route leaked")
                counts = plans[-1]
                check(
                    counts.builds == 1
                    and counts.forward == WIDTH // SEGMENT
                    and counts.replay >= counts.forward
                    and counts.bytes == WIDTH,
                    "incomplete or repeated lexical plan",
                )
            trainable = {k: p.grad for k, p in net.module.named_parameters() if p.requires_grad}
            grads.append(fingerprint(trainable))

    backward = bind(train.backward, torch=CpuAutocast(), execution=SimpleNamespace(section=section))
    native = bind(train.update, backward=backward)
    # Unwind the active row even if the forward or checkpoint replay raises.
    with ExitStack() as row:
        result = native(
            net, opt, data, start, WIDTH, BATCH, step, torch.device("cpu"), settings, generated
        )
    check(
        len(inputs) == len(grads) == ROWS
        and (not planned or net.module._route is None)
        and labels == (16 if rank == 0 else 0)
        and result["batch"] == BATCH
        and result["width"] == WIDTH
        and result["packed"] is None
        and result["answer_count"] == 16
        and all(math.isfinite(result[k]) for k in SCORES),
        "incomplete or nonfinite generated update",
    )
    boundary = state(net.module, opt, step, True)
    boundary.update(loss=loss_digest(result), objective=result["objective"], norm=result["grad"])
    return (inputs, grads, boundary), plans


def _pair(decoder):
    torch.manual_seed(SEED + dist.get_rank())
    cfg = architecture.preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        hierarchy=decoder == "diffusion",
        decoder=decoder,
        ce_chunk=13,
    )
    settings = recipe("lexical" if cfg.hierarchy else "ar", cfg)
    check(
        (WORLD, WIDTH, BATCH) == (2, 256, 8)
        and settings.policy is None
        and settings.stream == {str(WIDTH): [SEGMENT, GROUP]}
        and WIDTH > SEGMENT * GROUP,
        "expected nested checkpointing on the short generated fixture",
    )
    data = fixture.Generated(width=WIDTH, vocabulary=cfg.text_vocab)
    base, trial = architecture.Model(cfg), Research(cfg)
    trial.load_state_dict(base.state_dict(), strict=True)
    nets = [
        DDP(m.train(), gradient_as_bucket_view=True, bucket_cap_mb=64, broadcast_buffers=False)
        for m in (base, trial)
    ]
    opts = [train.optimizer(m, False) for m in (base, trial)]
    initial = train.consensus(state(base, opts[0], 0, False))
    check(state(trial, opts[1], 0, False) == initial, "initialization mismatch")

    matched = []
    for step in (1, 2):
        original, empty = _update(nets[0], opts[0], data, settings, step)
        candidate, plans = _update(nets[1], opts[1], data, settings, step)
        check(not empty and len(plans) == ROWS, "missing treatment")
        check(original == candidate, "inputs, gradients, losses, AdamW or model bytes differ")
        inputs, grads, boundary = candidate
        train.consensus(boundary)
        ranks = train.gather((inputs, grads))
        check(
            [a == b for a, b in zip(ranks[0][1], ranks[1][1], strict=True)]
            == [False] * (ROWS - 1) + [True],
            "unexpected gradient synchronization",
        )
        # Bytes are summed across consecutive row lifetimes, never a peak-memory estimate.
        fields = ("builds", "forward", "replay", "bytes")
        totals = torch.tensor([sum(getattr(p, k) for p in plans) for k in fields])
        dist.all_reduce(totals)
        matched.append(
            dict(
                **boundary,
                input_and_accumulation_sha256=digest(ranks),
                route_totals=dict(zip(fields, totals.tolist(), strict=True)),
            )
        )
    return dict(decoder=decoder, hierarchy=cfg.hierarchy, initial=initial["model"], updates=matched)


def _rank(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=WORLD,
        init_method=(root / "group").as_uri(),
        timeout=timedelta(minutes=8),
    )
    try:
        cases = [_pair(decoder) for decoder in ("diffusion", "ar")]
        dist.barrier()
        if rank == 0:
            (root / "checks").write_text(json.dumps(cases, allow_nan=False))
    finally:
        dist.destroy_process_group()


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", required=True, type=Path)
    out = cli.parse_args().out
    check(
        out.is_absolute()
        and out.resolve() == out
        and out.parent.is_dir()
        and not out.exists()
        and not out.is_symlink()
        and not out.is_relative_to(Path(__file__).resolve().parents[3]),
        "expected a new absolute receipt outside the checkout",
    )
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1
        and not dist.is_initialized(),
        "use CUDA_VISIBLE_DEVICES='' and one CPU thread",
    )
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        mp.start_processes(_rank, args=(root,), nprocs=WORLD, start_method="spawn")
        checks = json.loads((root / "checks").read_bytes())
    receipt = dict(
        protocol="lexical-route-replay-cpu-v1",
        backend="gloo",
        device="cpu",
        torch=str(torch.__version__),
        autocast="bfloat16",
        synthetic=True,
        hardware_qualified=False,
        world_size=WORLD,
        batch=BATCH,
        width=WIDTH,
        segment=SEGMENT,
        group=GROUP,
        initial_seed=SEED,
        no_sync_rows_per_rank=ROWS - 1,
        plain_positions=6 * WIDTH,
        answer_tokens_per_rank=[16, 0],
        matched_input_loss_gradient_model_adamw=True,
        checks=checks,
    )
    with out.open("x") as f:
        print(json.dumps(receipt, allow_nan=False, sort_keys=True, indent=2), file=f)


if __name__ == "__main__":
    main()
