"""Development-only H100 observer with explicit completion or a per-rank failure record."""

import argparse
from datetime import timedelta
import gc
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist

from context_dev import archive
from data import check
from evaluation.long_context import digest
from . import capture, protocol as p, receipt


class Deadline(RuntimeError):
    pass


def cutoff(now, provided):
    deadline = now + 90 * 60 - 120
    if provided is not None:
        value = float(provided)
        check(math.isfinite(value) and value > 0, "invalid STOP_EPOCH")
        deadline = min(deadline, value)
    return deadline


def _node(rank):
    check(
        rank == int(os.environ["RANK"])
        and 0 <= rank < p.WORLD
        and p.WORLD
        == int(os.environ["WORLD_SIZE"])
        == int(os.environ["LOCAL_WORLD_SIZE"])
        == torch.cuda.device_count(),
        "one node of eight visible H100s required",
    )
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    hw = dict(
        device=torch.cuda.get_device_name(rank),
        precision="bf16",
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        nccl=str(torch.cuda.nccl.version()),
        allocator=torch.cuda.memory.get_allocator_backend(),
        total=torch.cuda.get_device_properties(rank).total_memory,
        compute=list(torch.cuda.get_device_capability(rank)),
    )
    receipt.hardware(hw)
    check(torch.cuda.is_bf16_supported(), "native BF16 required")
    torch.cuda.set_per_process_memory_fraction(p.CAP / hw["total"], rank)
    torch.cuda.manual_seed(p.SEED)
    torch.random.default_generator.manual_seed(p.SEED)
    np.random.seed(p.SEED)
    random.seed(p.SEED)
    return device, hw


class Guard:
    """Synchronize before a call. All eight workers honor the earliest requested stop."""

    def __init__(self, device, deadline):
        self.device = device
        self.deadline = deadline
        self.flag = torch.empty(1, dtype=torch.int32, device=device)

    def ready(self):
        self.flag.fill_(int(time.time() >= self.deadline))
        dist.all_reduce(self.flag, op=dist.ReduceOp.MAX)
        torch.cuda.synchronize(self.device)
        if self.flag.item():
            raise Deadline("profile deadline reached")


def _timed(model, x, method, guard):
    device = guard.device
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    free, total = torch.cuda.mem_get_info(device)
    guard.ready()
    start = time.perf_counter_ns()
    scores = capture.call(model, x, method)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter_ns() - start
    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    after, _ = torch.cuda.mem_get_info(device)
    check(before <= allocated <= reserved <= p.CAP, "allocator cap exceeded")
    return dict(
        scores=scores,
        elapsed_ns=elapsed,
        allocated_before=before,
        allocated_peak=allocated,
        reserved_peak=reserved,
        board_before=total - free,
        board_after=total - after,
    )


def _measure(model, docs, i, rank, guard, state):
    xs = [p.native._tensor(model, batch) for batch in docs]
    accuracy = []
    timings = []
    trace = np.empty(capture.SHAPE, dtype=capture.TRACE)
    for l, n in enumerate(p.LENGTHS):
        inputs = [x[:, -n:] for x in xs]
        state.update(length=n, phase="parity")
        scores = []
        for j, x in enumerate(inputs):
            state.update(batch=j, method=None)
            guard.ready()

            def probing(method):
                state.update(method=method)

            rows, trace[l, j] = capture.batch(model, x, on_method=probing)
            scores.append(rows)
        accuracy.append(scores)
        times = []
        for rep, b, k in p.trials(i, l, rank):
            state.update(
                phase="warmup" if rep < 0 else "timed", batch=b, method=p.METHODS[k], repeat=rep
            )
            point = _timed(model, inputs[b], p.METHODS[k], guard)
            times.append(dict(order=[rep, b, k], **point))
        timings.append(times)
        if rank == 0:
            print(json.dumps(dict(arm=p.ARMS[i], length=n, phase="measured")), flush=True)
    return accuracy, timings, trace


def _execute(args, device, hw, deadline, state):
    start = time.perf_counter()
    rank = device.index
    guard = Guard(device, deadline)
    state.update(phase="preflight")
    source = p.source_id()
    sides = p.inputs(args.checkpoint, args.sha256)
    registration = digest([source, hw, sides])
    check(
        all(x == registration for x in p.frozen._gather(registration)), "worker identity mismatch"
    )
    panel = p.documents(args.data)
    docs = p.samples(panel, rank)
    doc_pins = p.commitments(docs, rank)
    files = {}
    for i, (path, side) in enumerate(zip(args.checkpoint, sides, strict=True)):
        state.clear()
        state.update(arm=p.ARMS[i], phase="loader")
        guard.ready()
        model = p.load(path, args.data, device, rank, side, i)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            scores, timings, trace = _measure(model, docs, i, rank, guard, state)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        state.update(phase="private_readback")
        check(doc_pins == p.commitments(docs, rank), "development documents changed")
        record = dict(
            source=source,
            version=p.VERSION,
            panel=p.PANEL,
            tokenizer=p.TOKENIZER,
            identity=p.identity(i, args.sha256[i]),
            sidecar=digest(side),
            rank=rank,
            world=p.WORLD,
            hardware=hw,
            documents=doc_pins,
            accuracy=scores,
            timings=timings,
        )
        checksum = receipt.save_rank(args.out, i, rank, record, trace)
        del record, scores, timings, trace
        for worker, value in enumerate(p.frozen._gather(checksum)):
            files[receipt._stem(i, worker)] = value
        if rank == 0:
            print(json.dumps(dict(arm=p.ARMS[i], phase="rank_files_verified")), flush=True)
    state.clear()
    state.update(phase="complete_readback")
    guard.ready()
    check(source == p.source_id(), "observer changed during measurement")
    if rank == 0:
        pin = receipt.finish(args.out, args.sha256, files, time.perf_counter() - start, source)
        print(json.dumps(dict(complete_sha256=pin, studies=len(p.ARMS))), flush=True)
    dist.barrier(device_ids=[rank])


def _failure(args, rank, state, error):
    reason = (
        "deadline"
        if isinstance(error, Deadline)
        else (
            "cuda_out_of_memory"
            if isinstance(error, torch.cuda.OutOfMemoryError)
            else type(error).__name__
        )
    )
    marker = dict(
        split="development",
        status="incomplete",
        rank=rank,
        reason=reason,
        allocator_cap_bytes=p.CAP,
        progress=state,
    )
    archive.save(args.out / f"failed-{rank:02d}.json", marker)
    print(json.dumps(marker), flush=True)


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--checkpoint", nargs=4, type=Path, required=True)
    cli.add_argument("--sha256", nargs=4, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    os.umask(0o077)
    deadline = cutoff(time.time(), os.environ.get("STOP_EPOCH"))
    rank = int(os.environ["LOCAL_RANK"])
    device, hw = _node(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    try:
        if rank == 0:
            args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        dist.barrier(device_ids=[rank])
        state = {}
        try:
            _execute(args, device, hw, deadline, state)
        except Exception as exc:
            _failure(args, rank, state, exc)
            raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
