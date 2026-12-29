"""Train exactly one configuration and seed on one eight-H100 node."""

import argparse
import fcntl
import json
import os
import statistics
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from data import Bundle, bundles, bundle_path, check, read, save, sha
from .config import Recipe, STEPS, ENDS, INVENTORY, LONG_DEV, releases, identity
from .objective import Batch, combine, inputs, placements
from .store import Charge, append, mark, prune, publish, reconcile, restore


def gather(item):
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, item)
    return parts


def consensus(value):
    check(all(v == value for v in gather(value)), "rank mismatch")
    return value


def optimizer(model, fused):
    groups = [
        dict(
            params=[p for p in model.parameters() if p.requires_grad and (p.ndim >= 2) == decay],
            weight_decay=0.1 if decay else 0.0,
        )
        for decay in (False, True)
    ]
    return torch.optim.AdamW(groups, lr=0.0003, betas=(0.9, 0.95), fused=fused)


def backward(net, bundle, begin, portion, step, batch, device, recipe, packed, extra=None):
    """Denominators are global. DDP averages rank gradients exactly once per step."""
    rank, world = dist.get_rank(), dist.get_world_size()
    groups = placements(portion, rank, world, packed)
    stat = torch.zeros(5, device=device)
    for k, idx in enumerate(groups):
        rows, linked, seeds = inputs(bundle, begin, idx, step, device, recipe)
        options = {"policy": tuple(recipe.policy) if packed else None}
        if extra:
            options.update(extra(rows, idx, seeds))
        with net.no_sync() if k + 1 < len(groups) else nullcontext():
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                cache_enabled=False,
                enabled=device.type == "cuda",
            ):
                out = net(*rows, **options)
                loss, chunk = combine(out, linked, batch, recipe, world)
            loss.backward()
        stat += chunk
        del out, loss, rows, chunk
    dist.all_reduce(stat)
    check(torch.isfinite(stat).all().item(), "nonfinite losses")
    return stat


def update(net, opt, data, begin, n, b, step, device, recipe, extra=None):
    dist.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    portion = data.rows[begin : begin + b]
    check(len(portion) == b, "incomplete global rows")
    batch = Batch.from_rows(portion, n)
    packed = recipe.policy is not None and b == 4 * dist.get_world_size() and n <= 16384
    opt.zero_grad(set_to_none=True)
    stat = backward(net, data, begin, portion, step, batch, device, recipe, packed, extra)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(gather(time.monotonic() - start))
    return dict(
        **batch.report(stat.tolist(), recipe),
        throughput=n * b / elapsed,
        seconds=elapsed,
        grad=float(norm),
        width=n,
        batch=b,
        packed=recipe.policy if packed else None,
        lr=opt.param_groups[0]["lr"],
    )


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.max_memory_reserved(device)
    external = max(0, total - free - torch.cuda.memory_reserved(device))
    board = reserved + external
    vals = torch.tensor(
        [reserved, board, torch.cuda.max_memory_allocated(device), board / total],
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(vals, op=dist.ReduceOp.MAX)
    check(vals[3].item() < 0.99, "memory headroom exhausted")
    return dict(
        zip(
            ("reserved_gib", "board_gib", "allocated_gib"), (vals[:3] / 2**30).tolist(), strict=True
        )
    )


def evaluate_dev(model, root, recipe, n, retrieve):
    if recipe.model == "legacy_b":
        from evaluate import aggregate, evaluate
    else:
        from evaluation.development import aggregate, evaluate
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        part = evaluate(model, root, dist.get_rank(), dist.get_world_size(), n, retrieve)
    report = aggregate(gather(part))
    model.train()
    check(not retrieve or len(report["trials"]) == 40, "retrieval inventory")
    return report


def score(model, root, out, recipe, step, stage, n, last):
    cap = 16384 if n == 15936 else n
    report = evaluate_dev(model, root, recipe, cap, step == 128 or last or step in ENDS)
    allowed = True
    if step in ENDS:
        if recipe.model == "legacy_b":
            from evaluate import gate
        else:
            from evaluation.development import gate
        refs = [read(out / f"dev-{s}.json") for s in sorted({128, *ENDS[:stage]})]
        allowed = all(gate(report, r) for r in refs)
        if allowed and stage in (1, 3):
            extra = evaluate_dev(model, root, recipe, 131072, True)
            allowed = all(gate(extra, r) for r in refs)
            if not dist.get_rank():
                save(out / f"gate-131072-{step}.json", extra)
        report["promotion"] = bool(allowed)
    return report, consensus(bool(allowed))


def profile(out):
    rows = [json.loads(l) for l in (out / "training.jsonl").read_text().splitlines()][20:120]
    check(len(rows) == 100, "missing timed updates")
    result = dict(
        warmup=20,
        measured=100,
        first=21,
        last=120,
        median_throughput=statistics.median(r["throughput"] for r in rows),
        median_seconds=statistics.median(r["seconds"] for r in rows),
        peak_board_gib=max(r["board_gib"] for r in rows),
        peak_reserved_gib=max(r["reserved_gib"] for r in rows),
    )
    save(out / "profile.json", result)


def run(recipe, root, out, device, charge):
    rank, world = dist.get_rank(), dist.get_world_size()
    check(recipe.model == "legacy_b", "research integration requires its own release")
    verified = releases(root)
    torch.manual_seed(recipe.seed)
    with torch.device(device):
        model = recipe.build()
    if recipe.model == "legacy_b":
        check(model.owners() == dict(H=99511040, L=100124800), "parameter count")
    opt = optimizer(model, True)
    net = DDP(
        model,
        device_ids=[rank],
        bucket_cap_mb=64,
        gradient_as_bucket_view=True,
        broadcast_buffers=False,
    )
    base = consensus(
        dict(
            config=asdict(model.cfg),
            recipe=recipe.fixed(),
            seed=recipe.seed,
            world=world,
            source=identity(recipe.model),
            inventory=INVENTORY,
            screen=verified["screen"],
            long_dev=LONG_DEV,
        )
    )
    latest = out / "latest.json"
    state = dict(
        **base,
        step=0,
        tokens=0,
        hours=0.0,
        pins=sorted(recipe.pin_steps),
        cost_steps={},
        best={},
        data={},
    )
    cursor = consensus(read(latest) if latest.exists() else None)
    if cursor:
        step = cursor["step"]
        check(cursor["file"] == f"step-{step:06d}.pt", "bad pointer")
        state = restore(out / cursor["file"], model, opt, {**base, "step": step}, cursor["sha256"])
        for name, digest in state["data"].items():
            check(verified[name] == digest, "wrong release")
        check(recipe.steps >= step, "cannot rewind")
    if not rank:
        reconcile(out, state["step"])
        if state["step"] >= 120 and not (out / "profile.json").exists():
            profile(out)
        check(charge.previous + 1e-6 >= state["hours"], "missing wall accounting")
        save(
            out / "run.json",
            dict(**base, requested=recipe.steps, params=sum(p.numel() for p in model.parameters())),
        )
        mark(out, "running")
    dist.barrier()
    if state.get("blocked"):
        return "held at development gate"
    if state["step"] == recipe.steps:
        return "complete"

    def stopping():
        return (out / "pause").exists() or time.time() >= float(os.environ.get("STOP_EPOCH", "inf"))

    for start, n, b, count in bundles():
        if start > recipe.steps:
            break
        if start + count - 1 <= state["step"]:
            continue
        path = bundle_path(root, start)
        check(sha(path / "release.json") == verified[path.name], "release changed at load")
        data = Bundle(path)
        check(data.x.shape == (count * b, n), "wrong shape")
        state["data"][path.name] = verified[path.name]
        for step in range(max(start, state["step"] + 1), min(start + count, recipe.steps + 1)):
            stage = STEPS[step - 1][0]
            tokens = state["tokens"] + n * b
            for group in opt.param_groups:
                group["lr"] = recipe.lr(step, tokens)
            metrics = update(net, opt, data, (step - start) * b, n, b, step, device, recipe)
            state.update(step=step, tokens=tokens)
            last = step == recipe.steps
            pause = any(gather(stopping()))
            hours = gather(charge.hours() if not rank else None)[0]
            cost_crossings = [
                h for h in recipe.pin_hours if hours >= h and str(h) not in state["cost_steps"]
            ]
            if cost_crossings:
                state["cost_steps"].update({str(h): step for h in cost_crossings})
                state["pins"].append(step)
            due = (
                step in (1, 2)
                or step % 128 == 0
                or step in ENDS
                or step in state["pins"]
                or pause
                or last
            )
            report = None
            if step > 2 and (step % 128 == 0 or step in ENDS or last):
                report, allowed = score(model, root, out, recipe, step, stage, n, last)
                metrics["dev"] = report["denoise"]
                if not allowed:
                    state["blocked"] = step
                if metrics["dev"] < state["best"].get(str(stage), [float("inf")])[0]:
                    state["best"][str(stage)] = [metrics["dev"], step]
            metrics.update(memory(device))
            if not rank:
                state["hours"] = charge.hours()
                charge.record(step, "update")
                row = dict(step=step, tokens=tokens, stage=stage, hours=state["hours"], **metrics)
                append(out / "training.jsonl", row)
                if step == 120:
                    profile(out)
                if due:
                    if report:
                        report["hours"] = state["hours"]
                        save(out / f"dev-{step}.json", report)
                    publish(out / f"step-{step:06d}.pt", model, opt, state)
                    prune(out, state)
                    charge.record(step, "checkpoint")
                if due or step % 8 == 0:
                    print(row, flush=True)
            if due:
                dist.barrier()
                if step in (1, 2):
                    cursor = read(latest)
                    state = restore(
                        out / cursor["file"], model, opt, {**base, "step": step}, cursor["sha256"]
                    )
                    dist.barrier()
                    if not rank:
                        charge.record(step, "restored")
            if state.get("blocked"):
                if not rank:
                    save(out / "blocked.json", dict(step=step, reason="development gate"))
                return "held at development gate"
            if last:
                return "complete"
            if pause:
                return "paused at checkpoint"
    raise RuntimeError("incomplete schedule")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--config", type=Path, required=True)
    args.add_argument("--data", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    a = args.parse_args()
    os.umask(0o077)
    recipe = Recipe(**read(a.config))
    rank = int(os.environ["LOCAL_RANK"])
    check(
        int(os.environ["WORLD_SIZE"]) == 8 and torch.cuda.device_count() == 8,
        "one eight-GPU node required",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "H100 required",
    )
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    a.out.mkdir(exist_ok=True, parents=True)
    charge = None
    if rank == 0:
        lock = (a.out / ".trainer.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        charge = Charge(a.out, 8)
        mark(a.out, "starting")
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    try:
        status = run(recipe, a.data.resolve(), a.out.resolve(), torch.device("cuda", rank), charge)
        dist.barrier()
        if rank == 0:
            charge.record(read(a.out / "latest.json")["step"], "exit")
            mark(a.out, status)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
