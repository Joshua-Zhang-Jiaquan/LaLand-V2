"""Disposable paired H/L training screen starting at the pinned step-1250 state."""

import argparse
import json
import math
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import import1250 as lineage
import torch
import torch.distributed as dist
from laland.hl_checkpoint import gather, publish, rank, together, world
from laland.hl_config import digest
from laland.hl_data import Corpus
from laland.hl_parallel import initialize
from laland.hl_train import continuation, instance, update, validate
from precision import fp8_training, smoke

GIB = 2**30
FIRST = 1251
N = 24
WARMUP = 4


def require(ok, desc):
    if not ok:
        raise ValueError(desc)


def restore_options(checkpoint, run):
    require(run["variant"] == "iterative" and run["history"], "wrong restore variant")
    return SimpleNamespace(
        resume=checkpoint, foundation=None, parent=None, seed=run["seed"], variant=run["variant"]
    )


def load(pilot, data, target):
    checkpoint = pilot / "a05/iterative/step-00001250"
    prior = lineage.original(checkpoint, "iterative")
    require(digest(prior) == lineage.PINS[1250], "checkpoint identity")
    src = prior["run"]
    lineage.compatible(src["target"], target)
    require(
        src["layout"] == dict(micro=16, accumulation=1, sharded=False, local=8, world=8),
        "unexpected DDP layout",
    )
    require(
        src["seed"] == 42
        and src["horizon"] == 3815
        and src["branch"] == 954
        and src["history"]
        and src["config"]["windows"] == 128
        and src["config"]["context"] == 4096,
        "wrong pilot",
    )
    corpus = Corpus(data)
    require(src["data"] == corpus.digest, "changed token store")
    saved = continuation(checkpoint, src, corpus, resume=True)
    # Keep the sequence grouping identical for both arms, with spare space for casts.
    config = dict(src["config"], activation_gib=32, min_power=7, ce_live_gib=54)
    run = dict(src, target=target, config=config, phase="screen")
    return (
        corpus,
        run,
        saved,
        restore_options(checkpoint, run),
    )


def minibatch(corpus, cursor):
    # Each worker takes every eighth window, matching hl_train.run_steps.
    return [
        dict(piece, acc=0)
        for j in range(rank(), 128, world())
        for piece in corpus.window(cursor + j)
    ]


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    external = max(0, total - free - torch.cuda.memory_reserved(device))
    return [
        torch.cuda.max_memory_allocated(device),
        torch.cuda.max_memory_reserved(device),
        external + torch.cuda.max_memory_reserved(device),
    ]


def run_arm(a):
    dev, target = initialize()
    require(
        world() == 8 and torch.cuda.get_device_capability(dev) == (9, 0),
        "expected eight Hopper GPUs",
    )
    torch.cuda.set_per_process_memory_fraction(
        71.25 * GIB / torch.cuda.get_device_properties(dev).total_memory, dev
    )
    # The same smoke test precedes both arms. Restoring the checkpoint resets the RNG.
    errors = together(lambda: smoke(dev))
    checks = gather(errors)
    together(
        lambda: publish(a.out / "kernel.json", dict(torch=torch.__version__, errors=checks)), True
    )
    corpus, run, saved, options = together(lambda: load(a.pilot, a.data, target))
    parent = digest(saved[0])
    require(
        len(set(gather((parent, corpus.digest, digest(run["config"]))))) == 1, "rank disagreement"
    )
    pair, _, model, optim, teacher, pca, start, cursor, spent = instance(
        options, run["config"], dev, corpus, run, saved
    )
    del saved
    require((start, cursor, spent) == (1250, 160000, 655360000), "wrong cursor")
    torch.cuda.empty_cache()
    together(
        lambda: publish(
            a.out / "arm.json",
            dict(
                mode=a.mode,
                source=run["source"],
                checkpoint=parent,
                data=corpus.digest,
                config=run["config"],
                layout=run["layout"],
                seed=run["seed"],
                horizon=run["horizon"],
                start=start,
                steps=1 if a.probe else N,
                warmup=0 if a.probe else WARMUP,
            ),
        ),
        True,
    )
    fp = a.mode == "fp8"
    with fp8_training(pair) if fp else nullcontext(Counter()) as stats:
        for step in range(FIRST, FIRST + (1 if a.probe else N)):
            stats.clear()
            dist.barrier()
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            pieces = minibatch(corpus, cursor)
            cursor += 128
            counts = Counter()
            for piece in pieces:
                counts[piece["source"]] += len(piece["ids"])
            sources = sum(gather(counts), Counter())
            require(sum(sources.values()) == 524288, "unexpected step size")
            metrics = update(pair, model, optim, teacher, pca, dev, run, pieces, step)
            torch.cuda.synchronize(dev)
            elapsed = time.perf_counter() - t0
            # Exclude diagnostic communication and development scoring from step time.
            reports = gather((elapsed, memory(dev), dict(stats)))
            peak = [max(r[1][i] for r in reports) / GIB for i in range(3)]
            counters = sum((Counter(r[2]) for r in reports), Counter())
            if fp:
                require(
                    all(
                        r[2].get("forward", 0) > 0 and r[2].get("backward", 0) > 0 for r in reports
                    ),
                    "missing native FP8 operations",
                )
            require(peak[2] <= 73, "screen exceeded 73 GiB board estimate")
            require(
                math.isfinite(metrics["ce"])
                and all(math.isfinite(g) for g in metrics["grad"].values()),
                "nonfinite step",
            )
            row = dict(
                step=step,
                seconds=max(x[0] for x in reports),
                positions=sum(sources.values()),
                sources=dict(sources),
                active_targets=metrics["active_targets"],
                lr_L=metrics["lr_L"],
                lr_H=metrics["lr_H"],
                ce=metrics["ce"],
                grad=metrics["grad"],
                gate=abs(float(pair.high.gate.detach())) * pair.gate_scale,
                allocated_GiB=peak[0],
                reserved_GiB=peak[1],
                board_GiB=peak[2],
                kernels=dict(counters),
            )
            if not rank():
                with (a.out / "updates.jsonl").open("a") as log:
                    print(json.dumps(row, allow_nan=False), file=log)
                print(a.mode, step, row["ce"], row["seconds"], flush=True)
    if a.probe:
        return
    # The hook is gone. Evaluate both end states using the same BF16/FP32 pilot path.
    scores = validate(model, corpus, dev, run)
    require(set(scores) == {"english", "chinese", "math", "qa"}, "missing domain")
    require(max(r[2] for r in gather(memory(dev))) <= 73 * GIB, "validation memory limit")
    together(lambda: publish(a.out / "dev.json", scores), True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("mode", choices=["bf16", "fp8"])
    for key in ("pilot", "data", "out"):
        parser.add_argument(key, type=Path)
    try:
        run_arm(parser.parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
