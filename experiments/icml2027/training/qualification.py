"""Check a replayed optimizer update and summarize synchronized throughput at each length."""

import json
import math
import statistics
import warnings

import torch
import torch.distributed as dist
from data import check, save

from .config import STARTS, STEPS


@torch.no_grad()
def sample(net, opt):
    """Compare evenly spaced values from every trainable parameter and both Adam moments."""
    pieces = []
    for p in net.parameters():
        if not p.requires_grad:
            continue
        check(p.grad is not None and p in opt.state, "unused trainable parameter")
        state = opt.state[p]
        for x in (p, state["exp_avg"], state["exp_avg_sq"]):
            stride = max(1, x.numel() // 16)
            pieces.append(x.flatten()[::stride][:16])
        pieces.append(state["step"].flatten().to(device=p.device, dtype=p.dtype))
    return torch.cat(pieces).float().cpu()


def replay_check(first, second, expected, actual):
    diffs = {}
    for key in ("denoise", "answers", "router", "state_loss", "objective", "grad"):
        a, b = first[key], second[key]
        check(
            math.isfinite(a)
            and math.isfinite(b)
            and math.isclose(a, b, rel_tol=0.002, abs_tol=1e-5),
            f"replay mismatch in {key}",
        )
        diffs[key] = abs(a - b)
    check(expected.shape == actual.shape and expected.numel() > 0, "replay sample shape")
    check(
        torch.isfinite(expected).all().item()
        and torch.allclose(expected, actual, rtol=0.002, atol=1e-5),
        "replay weights or optimizer mismatch",
    )
    return dict(
        loss_differences=diffs,
        values=expected.numel(),
        max_abs=(expected - actual).abs().max().item(),
    )


def memory(device):
    """Sample all ranks. Board peak is conservative, end usage is a separate point sample."""
    if device.type != "cuda":
        return {}
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.max_memory_reserved(device)
    external = max(0, total - free - torch.cuda.memory_reserved(device))
    board = reserved + external
    try:
        util = torch.cuda.utilization(device)
    except Exception as error:
        # NVML has provider-specific errors. Mark that sample missing and retain allocator data.
        warnings.warn(
            f"GPU activity telemetry unavailable ({type(error).__name__})", RuntimeWarning
        )
        util = -1
    local = torch.tensor(
        [
            reserved,
            board,
            torch.cuda.max_memory_allocated(device),
            board / total,
            (total - free) / total,
            util,
        ],
        device=device,
        dtype=torch.float64,
    )
    records = torch.empty((dist.get_world_size(), local.numel()), device=device, dtype=local.dtype)
    dist.all_gather_into_tensor(records.flatten(), local)
    vals = records.cpu()
    high = vals.amax(dim=0)
    check(high[3].item() < 0.99, "memory headroom exhausted")
    util_valid = bool(((vals[:, 5] >= 0) & (vals[:, 5] <= 100)).all())
    return dict(
        reserved_gib=high[0].item() / 2**30,
        board_gib=high[1].item() / 2**30,
        allocated_gib=high[2].item() / 2**30,
        peak_board_fraction=high[3].item(),
        mean_board_fraction=vals[:, 4].mean().item(),
        mean_gpu_busy=vals[:, 5].mean().item() / 100 if util_valid else None,
    )


def summarize(rows, stage):
    first = STARTS[stage]
    n = STEPS[first - 1][1]
    check(
        len(rows) == 120
        and all(r["step"] == first + i and r["width"] == n for i, r in enumerate(rows)),
        "missing timed updates",
    )
    measured = rows[20:]
    for row in measured:
        check(
            all(
                math.isfinite(row[k])
                for k in (
                    "objective",
                    "denoise",
                    "answers",
                    "router",
                    "state_loss",
                    "grad",
                    "seconds",
                    "throughput",
                    "peak_board_fraction",
                )
            )
            and row["seconds"] > 0
            and row["throughput"] > 0
            and 0 < row["peak_board_fraction"] < 0.99,
            "failed execution profile",
        )
    busy = [r["mean_gpu_busy"] for r in measured if r["mean_gpu_busy"] is not None]
    return dict(
        warmup=20,
        measured=100,
        first=first + 20,
        last=first + 119,
        width=n,
        stage=stage,
        median_throughput=statistics.median(r["throughput"] for r in measured),
        median_seconds=statistics.median(r["seconds"] for r in measured),
        training_throughput=sum(r["batch"] * n for r in measured)
        / sum(r["seconds"] for r in measured),
        peak_board_gib=max(r["board_gib"] for r in measured),
        peak_reserved_gib=max(r["reserved_gib"] for r in measured),
        peak_board_fraction=max(r["peak_board_fraction"] for r in measured),
        mean_board_fraction=statistics.mean(r["mean_board_fraction"] for r in measured),
        mean_gpu_busy=statistics.mean(busy) if len(busy) == 100 else None,
        gpu_busy_samples=len(busy),
        trainer_hours=rows[-1]["hours"] - rows[19]["hours"],
    )


def profile(out, stage):
    first = STARTS[stage]
    with (out / "training.jsonl").open() as f:
        rows = [json.loads(line) for i, line in enumerate(f, 1) if first <= i < first + 120]
    result = summarize(rows, stage)
    save(out / f"profile-{result['width']}.json", result)
    if stage == 0:
        save(out / "profile.json", result)
    return result


def prefer(records):
    """Choose a stable candidate within six percent of peak measured throughput."""
    check(records and len({r["width"] for r in records}) == 1, "mixed or missing profiles")
    valid = [
        r
        for r in records
        if r["measured"] == 100
        and r["warmup"] == 20
        and r["peak_board_fraction"] < 0.968
        and r["training_throughput"] > 0
    ]
    check(valid, "no safe execution profile")
    fastest = max(r["training_throughput"] for r in valid)
    efficient = [
        r
        for r in valid
        if r["training_throughput"] >= 0.94 * fastest
        and r["mean_board_fraction"] > 0.90
        and (r["mean_gpu_busy"] or 0) > 0.90
    ]
    return max(efficient or valid, key=lambda r: r["training_throughput"])
