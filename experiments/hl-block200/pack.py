"""Fixed global sample set and corruption seeds, with cost-balanced placement across ranks."""

import torch
from model import corruption
from data import check


def assign(links, rank, world):
    plain = [i for i, v in enumerate(links) if not v]
    linked = [i for i, v in enumerate(links) if v]
    check(
        len(plain) == 3 * world and len(linked) == world, "expected three plain rows per linked row"
    )
    return plain[rank::world] + [linked[rank]]


def inputs(data, begin, portion, rank, world, step, device):
    indices = assign([bool(r["answers"]) for r in portion], rank, world)
    samples = [data.get(begin + j) for j in indices]
    x, a = [
        torch.stack([torch.from_numpy(v) for v in values]).to(device)
        for values in zip(*samples, strict=True)
    ]
    noise = [
        corruption(x[i : i + 1], a[i : i + 1], 42 + step * 64 + j) for i, j in enumerate(indices)
    ]
    return (x, *(torch.cat(v) for v in zip(*noise, strict=True)))


def backward(net, rows, labels, router_weight, policy):
    plain_route_weight = router_weight / 4
    ce, route, mass = net(*rows, policy=policy)
    plain, linked = ce[:-1].sum(), ce[-1]
    loss = (
        0.99 * plain / 3
        + 0.01 * linked * torch.distributed.get_world_size() / labels
        + plain_route_weight * route.sum()
    )
    with torch.autocast(device_type=ce.device.type, enabled=False):
        loss.backward()
    return torch.stack([plain.detach(), linked.detach(), route.detach().sum(), 4 * mass.detach()])


def choose(records):
    valid = [r for r in records if r.get("rate", 0) > 0 and r["max_board"] < 0.968]
    if not valid:
        return None
    fastest = max(r["rate"] for r in valid)
    close = [r for r in valid if r["rate"] >= 0.94 * fastest]
    preferred = [r for r in close if r["min_board"] >= 0.918 and r["max_board"] <= 0.955]
    return max(
        preferred or close,
        key=lambda r: (
            r["min_board"] > 0.90,
            r["rate"] if r["min_board"] > 0.90 else r["min_board"],
        ),
    )


def calibrate(net, rows, labels, router_weight, gather):
    """No optimizer calls or collectives in a potentially failing forward/backward."""
    import gc, time

    rank = torch.distributed.get_rank()
    device = rows[0].device
    records = []
    # First worker reached 84% with 12 layers, 1024 CE rows and 60 GiB.
    # Raise the retention budget and warm each candidate before timing.
    trials = [
        (12, 1024, 60),
        (12, 1024, 66),
        (13, 1024, 67),
        (12, 1536, 64),
        (12, 2048, 61),
        (13, 2048, 62),
        (14, 1024, 67),
        (14, 1536, 65),
    ]
    for policy in trials:
        net.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        failed = False
        try:
            with net.no_sync(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                warm = backward(net.module, rows, labels, router_weight, policy)
            check(torch.isfinite(warm).all().item(), "nonfinite warmup")
            del warm
            net.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start = time.monotonic()
            with net.no_sync(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                vals = backward(net.module, rows, labels, router_weight, policy)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            check(torch.isfinite(vals).all().item(), "nonfinite calibration")
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            del vals, norm
        except torch.cuda.OutOfMemoryError:
            failed = True
        net.zero_grad(set_to_none=True)
        if failed:
            gc.collect()
            torch.cuda.empty_cache()
        if any(gather(failed)):
            records.append(dict(policy=policy, oom=True))
        else:
            free, total = torch.cuda.mem_get_info()
            overhead = max(0, total - free - torch.cuda.memory_reserved())
            board = gather((torch.cuda.max_memory_reserved() + overhead) / total)
            records.append(
                dict(
                    policy=policy,
                    rate=524288 / max(gather(elapsed)),
                    min_board=min(board),
                    max_board=max(board),
                )
            )
        if not rank:
            print("packed calibration", records[-1], flush=True)
    selected = choose(records)
    net.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    return selected, records
