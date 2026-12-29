"""Frozen Phase A development diagnostic for the original 200M pilot."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

import data
import evaluate
import model
from data import PANEL, TOKENIZER, bundle_path, bundles, check, read, save, schedule, sha

from .interventions import trial
from .statistics_dev import summarize

PILOT_MODULES = {
    "model": "914b4c2b16cc1208eb3264ab0405aabee3f604266d98a32faddfc25e244bbb9f",
    "data": "68eac728b24f73641332e256225ff05a3b925503181a243f316dae2d432f3962",
    "evaluate": "99705f62ba099ae76f1b6d44e5f318c528c2f3ae0fa7ada03dd1cf9be0ae5c38",
}
SOURCES = (
    "daea3bf9bc5703a97716407e2894b66d19e588557b274b7124631b0080f1e50c",
    "5098bf7d68cd21c2c1f8129402e82d4e3b984518ed605be03a93d9902606d0b7",
    "4d930c8874169572211b271f5f941a8b0cca954f079d5d66e933ddccb0d6185e",
)
SCREENS = {
    "A": "b722556c5653706bf52052dda2b74061f85859c5a40f62a532f85827ddaebb0b",
    "B": "3bff33644229c6bfe404fb3691b9f31a3b01b6dedba60dff0911a2fa31125987",
}
SCREEN = "2c98e65cd02fa7174fc21e00255d01bc30a4d43f99651aaffca6d3c1df68abf1"
LONG_DEV = "48e2eef6d7a2ee5e257f5d14064535de99a4c039ae50f07c92a72bc409c75fbb"


def evaluator_identity():
    for module in (model, data, evaluate):
        check(sha(module.__file__) == PILOT_MODULES[module.__name__], "unexpected pilot module")
    files = ("diagnose.py", "interventions.py", "statistics_dev.py")
    return hashlib.sha256(
        "".join(sha(Path(__file__).with_name(f)) for f in files).encode()
    ).hexdigest()


def receipt(path, root):
    meta = read(path.with_suffix(".json"))
    h = meta.pop("sha256")
    arm, step = meta["arm"], meta["step"]
    check(path.suffix == ".pt" and path.is_file(), "missing checkpoint")
    cfg = model.pilot(arm == "B")
    check(arm in ("A", "B") and meta["config"] == asdict(cfg), "wrong configuration")
    check(meta["seed"] == 42 and meta["world"] == 8, "unknown training protocol")
    plan = list(schedule())
    check(
        type(step) is int and 128 <= step <= len(plan) and (arm == "B" or step == 128),
        "requires a screen or continuation",
    )
    check(meta["tokens"] == sum(n * b for _, n, b in plan[:step]), "invalid cursor")
    source = SOURCES[0 if step <= 815 else 1 if step <= 922 else 2]
    check(meta["source"] == source, "unrecognized trainer revision")
    if step == 128:
        check(h == SCREENS[arm], "wrong screen payload")
    check(meta["screen"] == SCREEN == sha(root / "screen/release.json"), "wrong screen release")
    check(
        meta["long_dev"] == LONG_DEV == sha(root / "long-dev/release.json"),
        "wrong long dev release",
    )
    expected = {
        bundle_path(root, i).name: sha(bundle_path(root, i) / "release.json")
        for i, _, _, _ in bundles()
        if i <= step
    }
    check(meta["data"] == expected, "training data lineage")
    return cfg, meta, h


def load_checkpoint(path, root, device, rank):
    cfg, meta, h = receipt(path, root)
    if rank == 0:
        check(sha(path) == h, "checkpoint checksum")
    identities = [None] * dist.get_world_size()
    dist.all_gather_object(identities, (meta, h, evaluator_identity()))
    check(all(x == identities[0] for x in identities), "inconsistent workers")
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check(raw["meta"] == meta and bool(raw["optimizer"]["state"]), "checkpoint lineage")
    with torch.device(device):
        m = model.LaLaLanD(cfg).float()
    m.load_state_dict(raw["model"], strict=True)
    check(m.owners() == dict(H=99511040, L=100124800), "parameter mismatch")
    check(
        torch.stack([torch.isfinite(w).all() for w in m.parameters()]).all().item(),
        "nonfinite checkpoint",
    )
    return m.eval(), dict(
        arm=meta["arm"],
        step=meta["step"],
        positions=meta["tokens"],
        seed=meta["seed"],
        source=meta["source"],
        sha256=h,
        evaluator=identities[0][2],
    )


def execute(args, rank, world):
    start = time.perf_counter()
    out = args.out
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        # No retries into a completed or partially written directory.
        check(not any(out.iterdir()), "use an empty output directory")
        with (out / "running").open("x") as f:
            f.write("phase A development\n")
    dist.barrier()
    device = torch.device("cuda", rank)
    m, identity = load_checkpoint(args.checkpoint, args.data, device, rank)
    panel = evaluate.panel(args.data)
    rows = []
    if not rank:
        print("validated", identity, flush=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for ordinal in range(rank, 40 * args.repeats, world):
            rep, i = divmod(ordinal, 40)
            d, j = divmod(i, 20)
            row = trial(m, panel[d, j], ("english", "chinese")[d], j, rep)
            rows.append(row)
            if not rank:
                print("rank 0 completed", len(rows), "trials", flush=True)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_reserved(device) / 2**30
    parts = [None] * world
    dist.all_gather_object(parts, dict(rows=rows, peak=peak, seconds=time.perf_counter() - start))
    if not rank:
        records = sorted(
            [r for p in parts for r in p["rows"]], key=lambda r: (r["domain"], r["id"], r["repeat"])
        )
        report = summarize(records, args.repeats)
        report.update(
            phase="A",
            split="development",
            span=16384,
            checkpoint=identity,
            panel=PANEL,
            tokenizer=TOKENIZER,
            world=world,
            precision="bf16",
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            peak_reserved_gib=max(p["peak"] for p in parts),
            worker_seconds=max(p["seconds"] for p in parts),
        )
        save(out / "trials.json", records)
        save(out / "diagnostic.json", report)
        save(
            out / "complete.json",
            dict(
                files={name: sha(out / name) for name in ("diagnostic.json", "trials.json")},
                checkpoint=identity,
                split="development",
            ),
        )
        (out / "running").unlink()
        print(
            "development diagnostic complete",
            report["paired"]["wrong_minus_oracle_nll"],
            flush=True,
        )
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2, choices=range(1, 11))
    args = parser.parse_args()
    os.umask(0o077)
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    check(
        world == torch.cuda.device_count() == 8 and int(os.environ["RANK"]) == rank,
        "requires one 8-GPU node",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "requires BF16 H100",
    )
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        execute(args, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
