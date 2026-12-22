"""Identify the executing code and every worker, then verify a completed probe."""

import json
import math
import os
import socket
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist

from .data import checksum, digest


def build_identity():
    root = Path(__file__).resolve().parent
    files = [*sorted(root.glob("*.py")), root / "recipe.json"]
    revision = None
    if (root.parent / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(root.parent), "rev-parse", "HEAD"], text=True
        ).strip()
        files.append(root.parent / "scripts/30b.sh")
    # Also bind uncommitted changes and packaged installs without Git metadata.
    return dict(revision=revision, source=digest(json.dumps({p.name: checksum(p) for p in files})))


def live_target(device, data_parallel_only=False):
    """Called collectively on the actual ranks before model allocation."""
    if device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Production requires native CUDA BF16 support on every rank")
    props = torch.cuda.get_device_properties(device)
    local = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    world = dist.get_world_size() if dist.is_initialized() else 1
    worker = dict(
        data_parallel_only=data_parallel_only,
        build=build_identity(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        nccl=list(torch.cuda.nccl.version()) if world > 1 else None,
        node=int(os.environ.get("GROUP_RANK", "0")),
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        local_world=local,
        host=digest(socket.gethostname()),
        model=props.name,
        gpu=digest(
            str(
                getattr(props, "uuid", None)
                or f"{os.getenv('CUDA_VISIBLE_DEVICES')}:{device.index}"
            )
        ),
        capability=[props.major, props.minor],
        memory=props.total_memory,
    )
    workers = [worker]
    if world > 1:
        workers = [None] * world
        dist.all_gather_object(workers, worker)
    if (
        local < 1
        or world % local
        or any(
            w["build"] != worker["build"]
            or w["data_parallel_only"] != data_parallel_only
            or w["local_world"] != local
            or (w["node"], w["local_rank"]) != divmod(i, local)
            for i, w in enumerate(workers)
        )
    ):
        raise ValueError("Inconsistent source revision or worker layout across nodes")
    if len({(w["host"], w["gpu"]) for w in workers}) != world:
        raise ValueError("Multiple workers assigned to the same CUDA device")
    return dict(nodes=world // local, gpus_per_node=local, workers=workers)


def validate_probe(rows, manifest, workers, size, variant, *, target=None):
    if not target or len(target["workers"]) != workers:
        raise ValueError("Missing live hardware identity or wrong worker count")
    if len(rows) != 4 or not rows[0].get("run_id"):
        raise ValueError("Run a fresh four-step probe including a restart")
    baseline = variant == "baseline"
    for step, r in enumerate(rows, 1):
        frozen = step == 2 and not baseline
        teacher = "off" if baseline or step == 1 else "same_scan" if frozen else "frozen_A_to_27"
        expected = dict(
            run_id=rows[0]["run_id"],
            step=step,
            stage="ABBC"[step - 1],
            resumed_from=1 if step == 2 else None,
            device="cuda",
            bf16=True,
            world=workers,
            manifest=manifest,
            size=size,
            variant=variant,
            segment=16384,
            context=65536 if step == 4 else 4096,
            linked_streams=int(step == 4),
            teacher_source=teacher,
            backbone_frozen=int(frozen),
            probe_target=target,
            cholesky_failures=0,
        )
        for key, value in expected.items():
            if key not in r or r[key] != value:
                raise ValueError(
                    f"Probe step {step} mismatch for {key}. Reprobe on this build and layout."
                )
        for key in ("grad_norm", "seconds", "positions_per_second", "peak_bytes"):
            if not math.isfinite(r[key]) or r[key] <= 0:
                raise ValueError(f"Invalid probe {key}")
        required = set() if frozen else {"ar"}
        if teacher != "off":
            required.add("block_ce")
            if variant not in ("sparse", "iterative"):
                required.add("velocity")
        if step == 4 and variant not in ("baseline", "no_history"):
            required.add("router")
            if not all(
                type(r.get(k)) is int and r[k] > 0 for k in ("replayed_pages", "replay_positions")
            ):
                raise ValueError("Hardware probe did not exercise remote writer replay")
        if any(
            type(r["counts"].get(k)) is not int or r["counts"][k] <= 0 or k not in r["loss"]
            for k in required
        ) or not all(math.isfinite(v) for v in r["loss"].values()):
            raise ValueError(f"Missing or unstable loss on probe step {step}")


def require_probe(directory, manifest, size, variant, target):
    """Check publication and content of the actual snapshot, not just its log."""
    if directory is None:
        raise ValueError("Production requires --probe pointing to a completed CUDA probe")
    rows = [json.loads(line) for line in (directory / "train.jsonl").read_text().splitlines()]
    world = len(target["workers"])
    validate_probe(rows, manifest, world, size, variant, target=target)
    last = rows[-1]
    index = json.loads((directory / "checkpoints.json").read_text())
    path = directory / "step-00004.pt"
    if (
        index["run_id"] != last["run_id"]
        or path.name not in index["milestones"]
        or not path.is_file()
        or last.get("snapshot_sha256") != checksum(path)
    ):
        raise ValueError("Missing, unfinished or changed final probe checkpoint")
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        any(
            ck.get(k) != last[k]
            for k in ("step", "run_id", "world", "variant", "manifest", "probe_target")
        )
        or ck["config"]["size"] != size
        or not ck["config"].get("sanity")
        or not ck["model"]
        or not ck["optimizer"]["state"]
        or (variant != "baseline" and not ck["teacher"])
    ):
        raise ValueError("Probe checkpoint does not match the recorded run")
