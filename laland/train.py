"""Single-device or torchrun data-parallel trainer. Snapshots are at complete updates."""

import argparse
import copy
import gzip
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist

from .config import recipe
from .data import Corpus, checksum
from .model import VARIANTS, LaLand
from .objective import backward_example, calibrate, plan
from .packing import Sampler
from .schedule import allocate, scan_inventory, table, verify


def small_run(c):
    """Six actual optimizer updates, including both B teacher paths."""
    t = c["training"]
    t["segment"] = 256
    t["schedule"] = []
    t["linked_sequence_fraction_of_windows_by_length"] = {"512": 0, "1024": 1}
    first = 1
    for stage, n in zip("ABCDE", [1, 2, 1, 1, 1]):
        length = 512 if stage in "AB" else 1024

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


def save(path, payload):
    temp = path.with_suffix(".part")
    torch.save(payload, temp)
    temp.replace(path)


def train(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    else:
        torch.set_num_threads(args.threads)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    c = recipe(args.size)
    tiny = args.size == "tiny"
    if tiny:
        small_run(c)
    else:
        verify(c)
    t = c["training"]
    corpus = Corpus(args.data, verify=args.verify_data)
    if corpus.manifest["vocab"] != c["backbone"]["vocab"] or corpus.manifest["fixture"] != tiny:
        raise ValueError("Model and corpus preset mismatch")
    if not tiny and not args.until:
        scan_inventory(args.data / "inventory.csv", t)
    fingerprint = checksum(args.data / "manifest.json")
    t["data"]["revision"] = corpus.manifest["revision"]
    t["data"]["tokenizer"]["sha256"] = corpus.manifest["sha256"]["tokenizer.json"]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(t["seed"])
    m = LaLand(c, args.variant).to(device)
    opt = optimizer_for(m)
    amp = args.bf16 or device.type == "cuda"
    start = 0
    teacher = None
    state = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (ck["manifest"], ck["variant"], ck["config"]) != (fingerprint, args.variant, c):
            raise ValueError("Snapshot model, variant or corpus mismatch")
        start = ck["step"]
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
    for row in allocate(c, args.cap):
        step, stage = row["step"], row["stage"]
        if step <= start:
            continue
        if args.until and step > args.until:
            break
        if not tiny and (
            (step == 45001 and args.cap > 65536) or (step == 45501 and args.cap > 524288)
        ):
            from .evaluate import gate

            length = 131072 if stage == "D" else 524288
            path = out / f"gate-{length}.json"
            if not path.exists() or not gate(
                json.loads(path.read_text()), length, step - 1, fingerprint, args.variant
            ):
                raise ValueError(
                    f"Missing or failed {path}. Resume with --cap {65536 if stage == 'D' else 524288}."
                )
        now = time.perf_counter()
        # Each update has a deterministic random stream, independent of checkpoint I/O.
        torch.manual_seed(t["seed"] + step * world + rank)
        batch = sampler.batch(row)
        tasks, totals = plan(batch, row, c, args.variant)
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
        for task in tasks[rank::world]:
            sums.update(backward_example(m, active, task, totals, t["segment"], amp))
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
        grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        final = row["local_step"] == sampler.stages[stage]["updates"]
        if final and stage == "A" and args.variant != "baseline":
            if rank == 0:
                calibrate(m, corpus, 4 if tiny else 256)
            if world > 1:
                # PCA signs and bases must agree even across different GPU implementations.
                for tensor in m.probes.state_dict().values():
                    dist.broadcast(tensor, src=0)
            teacher = frozen_teacher(m)
        if rank == 0:
            metrics = {k: float(sums[k]) / n for k, n in totals.items() if n}
            record = dict(
                **row,
                loss=metrics,
                counts=dict(totals),
                grad_norm=float(grad),
                seconds=time.perf_counter() - now,
                linked=sampler.linked,
            )
            if final or step % 100 == 0:
                record.update(
                    inputs_by_source=sampler.used[stage], labels_by_source=sampler.labels[stage]
                )
            print(json.dumps(record), flush=True)
            with (out / "train.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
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
            if tiny or final or step % interval == 0 or step == args.until:
                save(
                    out / f"step-{step:05}.pt",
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
                    ),
                )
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
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--cap", type=int, choices=[65536, 131072, 524288, 1048576], default=1048576)
    cli.add_argument("--bf16", action="store_true")
    cli.add_argument("--verify-data", action="store_true")
    cli.add_argument("--threads", type=int, default=1)
    train(cli.parse_args())


if __name__ == "__main__":
    main()
