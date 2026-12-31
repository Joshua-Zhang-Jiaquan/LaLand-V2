"""Offline development checks for the actual frozen teacher and all training widths."""

import argparse
from hashlib import sha256
from dataclasses import replace
import gc
import json
from pathlib import Path

import torch
from architecture import corruption, extract_teacher
from campaign.matrix import TEACHER
from training.qualification import sample
from training.targets import load_teacher
from training.train import optimizer

from .model import ARMS, make
from .recipe import Recipe, design, schedule


def geometry(recipe, width):
    """Match training.train.update for a registered width on eight ranks."""
    per_global = {b for _, n, b in schedule.config.STEPS if n == width}
    schedule.require(
        type(width) is int and len(per_global) == 1, "unknown or ambiguous width"
    )
    batch = per_global.pop()
    packed = recipe.policy is not None and batch == 4 * 8 and width <= 16384
    if packed:
        return {"policy": tuple(recipe.policy)}
    segment, group = recipe.stream.get(str(width), [4096, 16])
    return dict(segment=segment, group=group, policy=None)


def backward(net, ids, target, *, options):
    width = ids.size(1)
    args = corruption(ids, torch.zeros_like(ids), 42, decoder="ar")
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        ce, _, _, aux = net(
            ids,
            *args,
            teacher=target,
            seeds=42,
            **options,
        )
        loss = ce.sum() / ids.numel() + 0.01 * aux
    loss.backward()
    schedule.require(
        torch.isfinite(loss)
        and all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in net.parameters()
            if p.requires_grad
        ),
        "invalid gradient",
    )
    return dict(width=width, parameters=sum(p.numel() for p in net.parameters()))


def check_teacher(root):
    teacher = None
    for arm in ARMS:
        torch.manual_seed(42)
        recipe = Recipe(**design(arm))
        net = recipe.build()
        if teacher is None:
            teacher = load_teacher(root / TEACHER, recipe, net, torch.device("cpu"))
            schedule.require(teacher.cfg.max_seq >= 524288, "teacher context too short")
            ids = torch.randint(96, (1, 320))
            ids[:, -36:-21] = ids[:, 16:31]
            with torch.inference_mode():
                output = extract_teacher(teacher, ids)
            hidden = output.clone()
        schedule.require(
            hidden.shape == (*ids.shape, net.cfg.d_model) and not hidden.requires_grad,
            "unexpected teacher targets",
        )
        result = backward(net, ids, hidden, options={"policy": (1, 1024, 0)})
        schedule.require(
            all(p.grad is None for p in teacher.parameters()),
            "teacher received gradient",
        )
        print(json.dumps(dict(arm=arm, teacher_verified=True, **result)), flush=True)
        del net
        gc.collect()


def widths(only=None):
    for i, width in enumerate(dict.fromkeys(n for _, n, _ in schedule.config.STEPS)):
        if only and width not in only:
            continue
        arm = ("P2", "D2")[i % 2]
        options = geometry(Recipe(**design(arm)), width)
        torch.manual_seed(42)
        net = make(arm, "tiny")
        net.cfg = replace(net.cfg, max_seq=524288)
        net.refiner.cfg = net.cfg
        ids = torch.randint(96, (1, width))
        ids[:, -36:-21] = ids[:, 16:31]
        target = torch.randn(1, width, net.cfg.d_model)
        opt = optimizer(net, False)
        result = backward(net, ids, target, options=options)
        opt.step()
        snapshot = sample(net, opt).detach()
        schedule.require(torch.isfinite(snapshot).all(), "invalid optimizer")
        result["optimizer_sample_sha256"] = sha256(
            snapshot.numpy().tobytes()
        ).hexdigest()
        result["sample_size"] = snapshot.numel()
        print(
            json.dumps(dict(arm=arm, synthetic=True, options=options, **result)),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--teacher-root", type=Path)
    scope.add_argument(
        "--width",
        action="append",
        type=int,
        choices=sorted({n for _, n, _ in schedule.config.STEPS}),
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.teacher_root is not None:
        check_teacher(args.teacher_root)
    else:
        widths(args.width)
