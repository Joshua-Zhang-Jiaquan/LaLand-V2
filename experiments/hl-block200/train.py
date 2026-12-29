"""Eight-way data parallel, two matched screens, then gated continuation."""

import argparse, math, os, time, sys, random, json, gc, hashlib
from pathlib import Path
from contextlib import nullcontext
from datetime import timedelta
from dataclasses import asdict
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import pack
from model import LaLaLanD, pilot, corruption
from data import read, save, check, sha, schedule, bundles, bundle_path, Bundle, TOTAL, SCREEN
from evaluate import evaluate, aggregate, select, gate

STEPS = list(schedule())
ENDS = {i + 1 for i, x in enumerate(STEPS) if i + 1 == len(STEPS) or STEPS[i + 1][0] != x[0]}
CODE = Path(__file__).resolve().parent


def identity():
    return hashlib.sha256(
        "".join(p.name + sha(p) for p in sorted(CODE.glob("*.py"))).encode()
    ).hexdigest()


def split_loss(output, batch, linked, labels, router_weight=0.05):
    ce, route, mass = output
    factor = 0.01 / labels if linked else 0.99 / (batch * 3 // 4)
    return factor * ce + router_weight * route / batch


def lr(step, tokens):
    if step <= 64:
        return 3e-4 * step / 64
    t = (tokens - 64 * 524288) / (TOTAL - 64 * 524288)
    return 3e-4 * (0.55 + 0.45 * math.cos(math.pi * t))


def optimizer(m, fused):
    groups = [
        dict(
            params=[p for p in m.parameters() if (p.ndim >= 2) == decay],
            weight_decay=0.1 if decay else 0.0,
        )
        for decay in (False, True)
    ]
    return torch.optim.AdamW(groups, lr=0.0003, betas=(0.9, 0.95), fused=fused)


def publish(path, m, opt, meta):
    tmp = path.with_suffix(".partial")
    torch.save(dict(model=m.state_dict(), optimizer=opt.state_dict(), meta=meta), tmp)
    h = sha(tmp)
    tmp.replace(path)
    check(sha(path) == h, "failed checkpoint publication")
    save(path.with_suffix(".json"), dict(sha256=h, **meta))


def restore(path, m, opt, expected):
    record = read(path.with_suffix(".json"))
    check(sha(path) == record.pop("sha256"), "corrupt checkpoint")
    d = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check(
        d["meta"] == record and all(record[k] == v for k, v in expected.items()),
        "wrong checkpoint lineage",
    )
    m.load_state_dict(d["model"], strict=True)
    opt.load_state_dict(d["optimizer"])
    return record


def gather(part):
    pieces = [None] * dist.get_world_size()
    dist.all_gather_object(pieces, part)
    return pieces


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    peak = torch.cuda.max_memory_reserved(device)
    board = peak + max(0, total - free - torch.cuda.memory_reserved(device))
    x = torch.tensor([peak, board], device=device, dtype=torch.float64)
    dist.all_reduce(x, op=dist.ReduceOp.MAX)
    reserved, estimate = (x / 2**30).tolist()
    check(estimate <= 0.99 * total / 2**30, "device headroom exhausted")
    return [reserved, estimate]


def dev(m, root, device, n, retrieve=True):
    m.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        part = evaluate(m, root, dist.get_rank(), 8, n, retrieve)
    report = aggregate(gather(part))
    m.train()
    return report


def mark(out, text):
    if dist.get_rank() == 0:
        print(text, flush=True)
        (out / "status").write_text(text + "\n")


def run(root, out, arm, stop):
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    path = out / arm
    path.mkdir(exist_ok=True)
    cfg = pilot(arm == "B")
    torch.manual_seed(42)
    with torch.device(device):
        m = LaLaLanD(cfg).float()
    check(m.owners() == dict(H=99511040, L=100124800), "parameter count")
    opt = optimizer(m, True)
    net = DDP(
        m,
        device_ids=[rank],
        gradient_as_bucket_view=True,
        bucket_cap_mb=64,
        broadcast_buffers=False,
    )
    base = dict(
        arm=arm,
        config=asdict(cfg),
        seed=42,
        world=8,
        source=identity(),
        screen=sha(root / "screen/release.json"),
        long_dev=sha(root / "long-dev/release.json"),
    )
    check(len(set(gather(json.dumps(base, sort_keys=True)))) == 1, "worker mismatch")
    latest = path / "latest.json"
    state = dict(**base, step=0, tokens=0, hours=0.0, best={}, data={})
    if latest.exists():
        checkpoint_path = path / read(latest)["file"]
        parent = read(checkpoint_path.with_suffix(".json"))
        # Accept only known initialization, first packing revision, or this source.
        if parent["source"] == "daea3bf9bc5703a97716407e2894b66d19e588557b274b7124631b0080f1e50c":
            state = restore(checkpoint_path, m, opt, dict(base, source=parent["source"]))
            state["pre_pack"] = dict(
                source=parent["source"], step=state["step"], sha256=parent["sha256"]
            )
            state["source"] = base["source"]
        elif parent["source"] == "5098bf7d68cd21c2c1f8129402e82d4e3b984518ed605be03a93d9902606d0b7":
            state = restore(checkpoint_path, m, opt, dict(base, source=parent["source"]))
            state["pre_retune"] = dict(
                source=parent["source"], step=state["step"], sha256=parent["sha256"]
            )
            state["source"] = base["source"]
        else:
            state = restore(checkpoint_path, m, opt, base)
        check(state["tokens"] == sum(n * b for _, n, b in STEPS[: state["step"]]), "cursor")
        for name, h in state["data"].items():
            check(sha(root / name / "release.json") == h, "replaced data")
    if state["step"] >= stop:
        return
    if (path / "blocked.json").exists():
        raise ValueError("unresolved gate")
    if state.get("pending_gate"):
        raise ValueError("previous gate incomplete")
    active = None
    profiled = False
    policy = None
    for start, n, batch, count in bundles():
        if state["step"] >= start + count - 1:
            continue
        if start > stop:
            break
        src = bundle_path(root, start)
        if not (src / "release.json").exists():
            mark(out, f"awaiting data {src.name}")
            return
        info = sha(src / "release.json")
        check(len(set(gather(info))) == 1, "different data on workers")
        data = Bundle(src)
        check(data.x.shape == (count * batch, n), "bundle mismatch")
        state["data"][src.name] = info
        for step in range(max(start, state["step"] + 1), min(start + count, stop + 1)):
            stage = STEPS[step - 1][0]
            if active != stage:
                mark(out, f"{arm} stage {stage} step {step} length {n}")
                active = stage
            dist.barrier()
            t0 = time.monotonic()
            torch.cuda.reset_peak_memory_stats(device)
            begin = (step - start) * batch
            portion = data.rows[begin : begin + batch]
            linked_count = sum(len(r["answers"]) > 0 for r in portion)
            labels = sum(b - a for r in portion for a, b in r["answers"])
            check(linked_count == batch // 4 and labels > 0, "unbalanced batch")
            rate = lr(step, state["tokens"] + n * batch)
            for g in opt.param_groups:
                g["lr"] = rate
            opt.zero_grad(set_to_none=True)
            stat = torch.zeros(4, device=device)
            packed = batch == 32 and n == 16384
            if packed:
                rows = pack.inputs(data, begin, portion, rank, 8, step, device)
                if not profiled:
                    selection, trials = pack.calibrate(net, rows, labels, cfg.router_weight, gather)
                    profiled = True
                    if selection:
                        policy = selection["policy"]
                    if not rank:
                        save(path / f"profile-{step}.json", dict(selected=selection, trials=trials))
                    mark(out, f"{arm} step {step} packed {policy}")
                    state["hours"] += max(gather(time.monotonic() - t0)) * 8 / 3600
                    torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.monotonic()
            if packed and policy:
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    stat = pack.backward(net, rows, labels, cfg.router_weight, policy)
                del rows
            else:
                for j in range(rank, batch, 8):
                    row, ann = data.get(begin + j)
                    x = torch.from_numpy(row).unsqueeze(0).to(device)
                    a = torch.from_numpy(ann).unsqueeze(0).to(device)
                    args = corruption(x, a, 42 + step * 64 + j)
                    linked = bool(ann.any())
                    with net.no_sync() if j + 8 < batch else nullcontext():
                        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                            result = net(x, *args)
                            loss = 8 * split_loss(result, batch, linked, labels, cfg.router_weight)
                        loss.backward()
                    stat[int(linked)] += result[0].detach()
                    stat[2] += result[1].detach()
                    stat[3] += result[2].detach()
                    del result, loss
            dist.all_reduce(stat)
            check(torch.isfinite(stat).all().item(), "nonfinite objective")
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize(device)
            dt = max(gather(time.monotonic() - t0))
            state.update(step=step, tokens=state["tokens"] + batch * n)
            plain, linked, router, mass = stat.tolist()
            log = dict(
                arm=arm,
                step=step,
                tokens=state["tokens"],
                lr=rate,
                width=n,
                grad=float(grad),
                denoise=plain / (n * (batch - linked_count)),
                answers=linked / labels,
                router=router / batch,
                background=mass / batch,
                seconds=dt,
                throughput=n * batch / dt,
            )
            if packed and policy:
                log["packed"] = policy
            boundary = step in ENDS
            last = step == stop
            launch_stop = max(
                gather(
                    int(
                        time.time() > float(os.environ.get("STOP_EPOCH", "inf"))
                        or (root / "pause").exists()
                    )
                )
            )
            due = (
                (packed and policy is not None and "retuned_at" not in state)
                or step in (1, 2, SCREEN)
                or (step % (32 if step <= SCREEN else 128) == 0)
                or boundary
                or last
                or launch_stop
            )
            if packed and policy:
                state.setdefault("retuned_at", step)
            report = None
            if due and step > 2:
                cap = STEPS[step - 1][1] if n != 15936 else 16384
                report = dev(m, root, device, cap, step == SCREEN or boundary)
                log["dev"] = report["denoise"]
                if step == SCREEN or boundary:
                    check(len(report["trials"]) == 40, "missing retrieval")
                if boundary:
                    ref = read(path / f"ref-{stage}.json")
                    # Recheck 128K eligibility before every promotion beyond 64K.
                    good = gate(report, ref) and gate(report, read(path / "ref-0.json"))
                    if stage in (1, 2, 3) and good and cap != 131072:
                        extra = dev(m, root, device, 131072)
                        if not rank:
                            save(path / f"gate128-{stage}.json", extra)
                        good = gate(extra, ref) and gate(extra, read(path / "ref-0.json"))
                    if not good:
                        state["pending_gate"] = step
            log["reserved_gib"], log["board_gib"] = memory(device)
            state["hours"] += max(gather(time.monotonic() - t0)) * 8 / 3600
            if due:
                file = f"step-{step:06d}.pt"
                key = str(stage)
                if report and report["denoise"] < state["best"].get(key, [float("inf")])[0]:
                    state["best"][key] = [report["denoise"], file]
                if not rank:
                    if report:
                        report["hours"] = state["hours"]
                        save(path / f"dev-{step}.json", report)
                        if step == SCREEN:
                            save(path / "ref-0.json", report)
                        if boundary:
                            save(path / f"ref-{stage+1}.json", report)
                    publish(path / file, m, opt, state)
                    save(latest, dict(file=file, step=step))
                    keep = set(
                        [file]
                        + [v[1] for v in state["best"].values()]
                        + [f"step-{s:06d}.pt" for s in ENDS | {SCREEN}]
                    )
                    for p in sorted(path.glob("step-*.pt"))[:-2]:
                        if p.name not in keep:
                            p.unlink()
                dist.barrier()
                if step == 2:
                    restore(path / file, m, opt, {**base, "step": 2})
                    dist.barrier()
            if not rank:
                with (path / "training.jsonl").open("a") as f:
                    print(json.dumps(log, allow_nan=False), file=f)
                if due or step % 8 == 0:
                    print(log, flush=True)
            if state.get("pending_gate"):
                if not rank:
                    save(path / "blocked.json", dict(step=step, reason="development gate"))
                mark(out, "held at development gate")
                return
            if launch_stop:
                mark(out, "paused at checkpoint")
                return
    check(state["step"] == stop, "missing training rows")


def main(root, out):
    rank = int(os.environ["LOCAL_RANK"])
    check(
        int(os.environ["WORLD_SIZE"]) == 8 and torch.cuda.device_count() == 8,
        "single eight GPU node required",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "H100 required",
    )
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=40))
    try:
        for arm in "AB":
            run(root, out, arm, SCREEN)
            dist.barrier()
            gc.collect()
            torch.cuda.empty_cache()
            if not all(gather((out / arm / "dev-128.json").exists())):
                return
            if any(
                gather(
                    (root / "pause").exists()
                    or time.time() > float(os.environ.get("STOP_EPOCH", "inf"))
                )
            ):
                mark(out, "paused at checkpoint")
                return
        scores = [read(out / arm / "dev-128.json") for arm in "AB"]
        selection = select(*scores)
        if not rank:
            save(out / "selection.json", selection)
        mark(out, "selected " + selection["winner"])
        dist.barrier()
        run(root, out, selection["winner"], len(STEPS))
        if not rank:
            last = read(out / selection["winner"] / "latest.json")
            if (
                last["step"] == len(STEPS)
                and not (out / selection["winner"] / "blocked.json").exists()
            ):
                mark(out, "complete")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
