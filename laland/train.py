"""Single-device or torchrun data-parallel trainer. Snapshots are at complete updates."""

import argparse
import copy
import gzip
import json
import os
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist

from .checkpoints import check_identity, gate, save_snapshot
from .config import recipe
from .data import Corpus, checksum
from .model import VARIANTS, LaLand
from .objective import backward_example, calibrate, plan
from .packing import Sampler
from .parallel import Distribution
from .prepare import requirements
from .probe import live_target
from .release import (
    check_launch,
    check_linked_coverage,
    check_target,
    requested_positions,
    require_packing,
)
from .schedule import allocate, scan_inventory, table, verify
from .telemetry import Metrics


def small_run(c, real=False, profile=False):
    """Six actual optimizer updates, including both B teacher paths."""
    t = c["training"]
    t["segment"] = 16384 if profile else 2048 if real else 256
    linked_length = 65536 if profile else 16384
    t["schedule"] = []
    t["linked_sequence_fraction_of_windows_by_length"] = {"512": 0, "1024": 1}
    if real:
        t["linked_sequence_fraction_of_windows_by_length"] = {"4096": 0, str(linked_length): 1}
    first = 1
    for stage, n in zip("ABCDE", [1, 2, 1, 1, 1]):
        length = 512 if stage in "AB" else 1024

        if real:
            length = 4096 if stage in "AB" else linked_length

        def lr(peak):
            return dict(start_or_peak=peak, final=peak / 2, warmup_updates=0)

        t["schedule"].append(
            dict(
                id=stage,
                first_update=first,
                last_update=first + n - 1,
                updates=n,
                global_input_tokens_per_update=length,
                updates_by_sequence_length={str(length): n},
                freeze_backbone_steps=int(stage == "B"),
                quota_tokens={"en_cc": length * n * 3 // 4, "zh_cc": length * n // 4},
                backbone_lr=lr(0.0004),
                head_lr=lr(0.0003 if stage != "A" else 0),
            )
        )
        first += n
    t["updates"] = first - 1
    totals = Counter()
    for stage in t["schedule"]:
        stage["input_tokens"] = sum(stage["quota_tokens"].values())
        totals.update(stage["quota_tokens"])
    t["input_tokens"] = sum(totals.values())
    if real:
        c["name"] = "LaLand real data sanity run"
        c["history"]["archive_pages"] = 8192
        c["backbone"]["vocab"] = t["data"]["tokenizer"]["vocab"] = 65536
        t["data"].update(quota_tokens=dict(totals), mix_percent={"en_cc": 75, "zh_cc": 25})
        return
    t["data"].update(
        repo="fixture",
        quota_tokens=dict(totals),
        mix_percent={"en_cc": 75, "zh_cc": 25},
        gated=False,
        category="synthetic execution test",
    )
    c["name"] = "LaLand tiny fixture"


def optimizer_for(model):
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            base = name.startswith("backbone.")
            groups.setdefault((base, p.ndim >= 2), []).append(p)
    spec = model.config["training"]["optimizer"]
    return torch.optim.AdamW(
        [
            dict(
                params=params, base=base, weight_decay=spec["weight_decay_matrices"] if decay else 0
            )
            for (base, decay), params in groups.items()
        ],
        lr=0.0,
        betas=tuple(spec["betas"]),
        eps=spec["eps"],
    )


def frozen_teacher(model):
    b = copy.deepcopy(model.backbone)
    b.layers = b.layers[: b.tap + 1]
    return b.eval().requires_grad_(False)


def preflight(c, corpus, path, cap=1048576):
    """Always check full source volume in production, even on a bounded launch."""
    t = c["training"]
    if not corpus.manifest["fixture"]:
        if not c["sanity"]:
            scan_inventory(path / "inventory.csv", t)
            # Check the shortest fallback even before the first full-context run.
            for src, targets in requirements(t, 0).items():
                profile = corpus.manifest["profile"].get(f"{src}.train", {})
                for length, n in targets.items():
                    if length == "all":
                        continue
                    above = profile.get("mass_above", {}).get(length)
                    if above is None or profile["tokens"] - above < n:
                        raise ValueError(
                            f"Insufficient intact {src} responses at context {length}. "
                            f"Need {n} positions including fallback demand. Rebuild before training."
                        )
            for src in ("en_cc", "zh_cc"):
                for split in ("val", "test"):
                    if corpus.manifest["profile"].get(f"{src}.{split}", {}).get("records", 0) < 20:
                        raise ValueError(f"Insufficient held-out records for {src}.{split}")
    for src, target in t["data"]["quota_tokens"].items():
        actual = corpus.manifest["profile"].get(f"{src}.train", {}).get("tokens", 0)
        if actual < target:
            raise ValueError(f"Insufficient manifest tokens for {src}: {actual} < {target}")


def train(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise ValueError("This training configuration needs CUDA BF16 support")
    else:
        torch.set_num_threads(args.threads)
    c = recipe(args.size)
    tiny = args.size == "tiny"
    profile = getattr(args, "profile", False)
    sanity = c["sanity"] = getattr(args, "sanity", False) or profile
    short = tiny or sanity
    if short:
        small_run(c, sanity, profile)
    else:
        verify(c)
    t = c["training"]
    local_leader = int(os.environ.get("LOCAL_RANK", "0")) == 0
    corpus = Corpus(args.data, verify=local_leader and (args.verify_data or not short))
    if corpus.manifest["vocab"] != c["backbone"]["vocab"] or corpus.manifest["fixture"] != (
        tiny and not sanity
    ):
        raise ValueError("Model and corpus preset mismatch")
    preflight(c, corpus, args.data, args.cap)
    if not short:
        require_packing(corpus, args.cap, getattr(args, "packing_report", None))
        demand = requested_positions(args.cap)
    if args.until is not None and not 1 <= args.until <= t["updates"]:
        raise ValueError("Invalid stop update")
    keep = getattr(args, "keep", 2)
    if keep < 1:
        raise ValueError("keep must be positive")
    run_id = uuid4().hex
    reference_sha256 = None
    current = args.resume
    fingerprint = checksum(args.data / "manifest.json")
    amp = args.bf16 or device.type == "cuda"
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        mode = "probe" if profile else "sanity" if sanity else "train"
        check_launch(args, mode, fingerprint, bf16=amp)
    target = None
    if not short or (profile and device.type == "cuda"):
        target = live_target(device, getattr(args, "data_parallel_only", False))
        if not short:
            check_target(getattr(args, "probe", None), fingerprint, args.size, args.variant, target)
    t["data"]["revision"] = corpus.manifest["revision"]
    t["data"]["tokenizer"]["sha256"] = corpus.manifest["sha256"]["tokenizer.json"]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(t["seed"])
    m = LaLand(c, args.variant).to(device)
    opt = optimizer_for(m)
    start = 0
    teacher = None
    state = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (ck["manifest"], ck["variant"], ck["config"]) != (fingerprint, args.variant, c):
            raise ValueError("Snapshot model, variant or corpus mismatch")
        if profile and ck.get("probe_target") != target:
            raise ValueError("Probe restart must use the original code and worker layout")
        start = ck["step"]
        run_id = ck["run_id"]
        reference_sha256 = ck["reference_sha256"]
        if start == t["schedule"][1]["last_update"] and not short:
            reference_sha256 = checksum(args.resume)
        if start >= (args.until or t["updates"]):
            raise ValueError("Requested updates already completed")
        if (out / "checkpoints.json").exists():
            registry = json.loads((out / "checkpoints.json").read_text())
            if registry["run_id"] != run_id or any(
                name > args.resume.name for name in registry["milestones"] + registry["periodic"]
            ):
                raise ValueError("Resume the most recent snapshot or use a fresh output directory")
        if start >= t["schedule"][3]["first_update"] and ck["cap"] != args.cap:
            if start != t["schedule"][3]["last_update"] or min(ck["cap"], args.cap) < 524288:
                raise ValueError("Cannot rewrite the length schedule of completed updates")
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if ck["teacher"] is not None:
            teacher = frozen_teacher(m)
            teacher.load_state_dict(ck["teacher"])
        state = ck["sampler"]
        del ck
    elif any(out.glob("*.pt")):
        raise ValueError("Choose a fresh output path or resume an existing snapshot")
    sampler = Sampler(corpus, t, state)
    if not short:
        check_linked_coverage(args.cap, demand, sampler.shortfalls())
    distribution = Distribution(world, rank, not getattr(args, "data_parallel_only", False))
    for row in allocate(c, args.cap, args.variant):
        step, stage = row["step"], row["stage"]
        if step <= start:
            continue
        if args.until and step > args.until:
            break
        if not short and (
            (step == 45001 and args.cap > 65536) or (step == 45501 and args.cap > 524288)
        ):
            length = 131072 if stage == "D" else 524288
            path = out / f"gate-{length}.json"
            passed = torch.zeros((), dtype=torch.int, device=device)
            if rank == 0 and path.exists():
                passed.fill_(
                    int(gate(json.loads(path.read_text()), check_identity(current), length))
                )
            if world > 1:
                dist.broadcast(passed, src=0)
            if not passed.item():
                raise ValueError(
                    f"Missing or failed {path}. Resume with --cap {65536 if stage == 'D' else 524288}."
                )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        now = time.perf_counter()
        # Each update has a deterministic random stream, independent of checkpoint I/O.
        torch.manual_seed(t["seed"] + step * world + rank)
        batch = sampler.batch(row)
        if not short and row["linked_streams"]:
            check_linked_coverage(args.cap, demand, sampler.shortfalls())
        tasks, totals = plan(batch, row, c, args.variant)
        if not sum(totals.values()):
            raise ValueError(f"Update {step} has no eligible labels")
        m.backbone.requires_grad_(not row["backbone_frozen"])
        for group in opt.param_groups:
            group["lr"] = float(row["backbone_lr" if group["base"] else "head_lr"])
        opt.zero_grad(set_to_none=True)
        active = teacher if row["teacher_source"] == "frozen_A_to_27" else m.backbone
        if stage == "A" or args.variant == "baseline":
            active = None
        elif teacher is None:
            raise RuntimeError("Missing calibrated foundation")
        sums = Counter()
        indices, group = distribution.assign(tasks, t["segment"])
        telemetry = Metrics(device, out, step, rank)
        with telemetry.collecting():
            for i in indices:
                # Give every stream and segment a stable noise sequence across process layouts.
                seed = t["seed"] + step * 1_000_003 + i * 65_537
                sums.update(
                    backward_example(m, active, tasks[i], totals, t["segment"], amp, group, seed)
                )
        diagnostics = telemetry.finish()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sync_start = time.perf_counter()
        if world > 1:
            # Global label counts are already known from the shared sampler. Sum,
            # never average per-rank means or apply AdamW to globally unused weights.
            params = [p for p in m.parameters() if p.requires_grad]
            used = torch.tensor([int(p.grad is not None) for p in params], device=device)
            dist.all_reduce(used)
            for p, live in zip(params, used.tolist()):
                if live:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad)
            for k in sorted(totals):
                value = torch.as_tensor(sums[k], dtype=torch.float32, device=device)
                dist.all_reduce(value)
                sums[k] = value
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sync_seconds = time.perf_counter() - sync_start
        grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        final = row["local_step"] == sampler.stages[stage]["updates"]
        if final and stage == "A" and args.variant != "baseline":
            if rank == 0:
                calibrate(m, corpus, 4 if short else 256, limit=256 if sanity else 1024)
            if world > 1:
                # PCA signs and bases must agree even across different GPU implementations.
                for tensor in m.probes.state_dict().values():
                    dist.broadcast(tensor, src=0)
            teacher = frozen_teacher(m)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
            if world > 1:
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            diagnostics["peak_bytes"] = int(peak)
        if rank == 0:
            metrics = {k: float(sums[k]) / n for k, n in totals.items() if n}
            record = dict(
                **row,
                run_id=run_id,
                world=world,
                variant=args.variant,
                size=args.size,
                manifest=fingerprint,
                device=device.type,
                bf16=amp,
                segment=t["segment"],
                resumed_from=start if step == start + 1 else None,
                loss=metrics,
                counts=dict(totals),
                grad_norm=float(grad),
                seconds=time.perf_counter() - now,
                linked=sampler.linked,
                linked_shortfalls=sampler.shortfalls(),
                context_workers=group.size if group else 1,
                **diagnostics,
                gradient_sync_seconds=sync_seconds,
            )
            record["positions_per_second"] = row["inputs"] / record["seconds"]
            record["context_bytes_per_second"] = diagnostics["context_bytes"] / record["seconds"]
            if final or step % 100 == 0:
                record.update(
                    inputs_by_source=sampler.used[stage], labels_by_source=sampler.labels[stage]
                )
            # Provenance and evidence sidecar. No gold offsets enter forward().
            ledger = out / "ledger"
            ledger.mkdir(exist_ok=True)
            with gzip.open(ledger / f"{step:05}.jsonl.gz", "wt") as f:
                for ex in batch:
                    f.write(
                        json.dumps(dict(task=ex.task, spans=ex.provenance, answers=ex.answers))
                        + "\n"
                    )
            if final or step % 100 == 0:
                table(
                    out / "realized.csv",
                    (
                        dict(stage=k, config_name=src, inputs=n, loss_tokens=sampler.labels[k][src])
                        for k, counts in sampler.used.items()
                        for src, n in counts.items()
                    ),
                )
            interval = t["validation"]["snapshot_intervals"][stage]
            if short or final or step % interval == 0 or step == args.until:
                current = save_snapshot(
                    out,
                    dict(
                        step=step,
                        config=c,
                        variant=args.variant,
                        manifest=fingerprint,
                        model=m.state_dict(),
                        optimizer=opt.state_dict(),
                        sampler=sampler.state(),
                        teacher=teacher.state_dict() if teacher else None,
                        cap=args.cap,
                        rng=torch.get_rng_state(),
                        world=world,
                        run_id=run_id,
                        reference_sha256=reference_sha256,
                        probe_target=target if profile else None,
                    ),
                    final,
                    keep,
                )
                if final and stage == "B" and not short:
                    reference_sha256 = checksum(current)
            if profile:
                record["probe_target"] = target
                if step == 4:
                    record["snapshot_sha256"] = checksum(current)
            # Publish the probe row only after snapshot and registry publication.
            print(json.dumps(record), flush=True)
            with (out / "train.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--size", choices=["1b", "pilot", "tiny"], default="1b")
    cli.add_argument("--variant", choices=VARIANTS, default="full")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--until", type=int)
    cli.add_argument(
        "--keep", type=int, default=2, help="periodic snapshots retained in addition to stage ends"
    )
    cli.add_argument(
        "--sanity",
        action="store_true",
        help="six bounded real-data validation updates, separate from production",
    )
    cli.add_argument(
        "--profile",
        action="store_true",
        help="bounded 4K/64K hardware check with production gradient segments",
    )
    cli.add_argument(
        "--packing-report", type=Path, help="complete packing proof for the selected production cap"
    )
    cli.add_argument("--probe", type=Path, help="completed CUDA restart probe for production")
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--cap", type=int, choices=[65536, 131072, 524288, 1048576], default=1048576)
    cli.add_argument("--bf16", action="store_true")
    cli.add_argument(
        "--data-parallel-only",
        action="store_true",
        help="disable automatic segmentation across workers",
    )
    cli.add_argument("--verify-data", action="store_true")
    cli.add_argument("--threads", type=int, default=1)
    train(cli.parse_args())


if __name__ == "__main__":
    main()
