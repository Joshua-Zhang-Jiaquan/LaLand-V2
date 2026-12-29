"""One frozen-model development measurement. No launcher or trainable step."""

from dataclasses import asdict
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from data import check, read, sha
from long_training import contract as c, policy
from long_training.worker import primary
from training import qualification, train
from . import contract as t, verify


def separate(path, *roots):
    out = Path(path).resolve()
    check(
        all(
            not out.is_relative_to(root.resolve()) and not root.resolve().is_relative_to(out)
            for root in roots
        ),
        "dedicated output outside immutable inputs required",
    )
    return out


def model_for_measurement(parent, child, plan, device):
    """Read only the terminal student state. No optimizer or teacher on accelerators."""
    training = read(child / "continuation.json")
    check(c.digest(training) == plan["continuation_sha256"], "continuation plan changed")
    recipe = c.plan_recipe(parent, training)
    side = t._regular(child, "step-010882.json")
    check(sha(side) == plan["files"][side.name], "sidecar changed")
    meta = read(side)
    check(meta.pop("sha256") == plan["checkpoint_sha256"], "checkpoint identity changed")
    # Rank zero checked this file's digest and AdamW cursor before issuing admission.
    snapshot = torch.load(
        t._regular(child, t.CHECKPOINT), map_location="cpu", mmap=True, weights_only=True
    )
    check(snapshot["meta"] == meta, "embedded metadata mismatch")
    with torch.device(device):
        model = policy.build(recipe, policy.schedule(recipe, training["policy"]))
    check(asdict(model.cfg) == meta["config"], "model shape changed")
    model.load_state_dict(snapshot["model"], strict=True)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        norms = torch.stack(
            [
                torch.linalg.vector_norm(x.float())
                for x in model.state_dict().values()
                if x.is_floating_point()
            ]
        )
        check(bool(torch.isfinite(norms).all()), "nonfinite student parameters")
    return model, recipe


def evaluate(model, recipe, root):
    """Fixed call shared by the original monolithic trainer and this separate worker."""
    with torch.inference_mode():
        report = train.evaluate_dev(model, root, recipe, t.WIDTH, True)
    model.eval()
    return report


def run(args):
    start = time.perf_counter()
    rank = int(os.environ["LOCAL_RANK"])
    check(
        0 <= rank == int(os.environ["RANK"]) < c.WORLD
        and int(os.environ["LOCAL_WORLD_SIZE"])
        == int(os.environ["WORLD_SIZE"])
        == torch.cuda.device_count()
        == c.WORLD,
        "one eight-card node required",
    )
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_name(device)
    check("H100" in gpu and torch.cuda.is_bf16_supported(), "H100 BF16 required")
    torch.cuda.set_per_process_memory_fraction(0.947, device)
    out = separate(args.out, args.parent, args.child, args.data)
    dist.init_process_group("nccl", timeout=timedelta(minutes=90))
    try:
        plan = train.consensus(c.checked_plan(args.plan, args.plan_sha256))
        check(plan["observer"] == t.source(), "observer source mismatch")
        ctx = None

        def admit():
            nonlocal ctx
            ctx = t.checked(args.parent, args.child, plan)
            out.mkdir(mode=0o700, parents=True, exist_ok=False)

        primary(admit)
        train.consensus(gpu)
        torch.cuda.reset_peak_memory_stats(device)
        model, recipe = model_for_measurement(args.parent, args.child, plan, device)
        report = evaluate(model, recipe, args.data.resolve())
        train.consensus(c.digest(report))
        torch.cuda.synchronize(device)
        memory = qualification.memory(device)

        def unchanged():
            check(
                t.source() == plan["observer"]
                and sha(t._regular(args.child, t.CHECKPOINT)) == plan["checkpoint_sha256"]
                and all(sha(t._regular(args.child, k)) == v for k, v in plan["files"].items())
                and all(
                    sha(t._regular(args.parent, k)) == v for k, v in ctx.training["files"].items()
                ),
                "changed sources, checkpoint or training records",
            )

        primary(unchanged)
        dist.barrier()
        elapsed = max(train.gather(time.perf_counter() - start))
        if rank == 0:
            measurement = dict(
                plan_sha256=args.plan_sha256,
                world=c.WORLD,
                backend="nccl",
                precision="bf16",
                device=gpu,
                seconds=elapsed,
                memory=memory,
            )
            stamp = verify.publish(out, ctx, report, measurement)
            print(json.dumps(dict(complete_sha256=stamp, review_required=True)), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()
