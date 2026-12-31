"""Synthetic-only active-clipping stress on private models inside two CPU ranks."""

import json
from pathlib import Path

import torch

from confirmation_training.binding import bind
from donor_65.members import sha
from window_gain import digest
from . import optimizer_cpu as cpu, require

FACTOR = 8
TOL = 0.000002


def build(*args, **kwargs):
    net, opt = cpu.restore(*args, **kwargs)
    for p in net.module.parameters():
        require(p.device.type == "cpu", "artificial scale is CPU-only")
        if p.requires_grad:
            p.register_hook(lambda grad: grad * FACTOR)
    return net, opt


def checked(net, *args, **kwargs):
    data, row = cpu.step_at(net, *args, **kwargs)
    norm = (
        torch.stack(
            [
                p.grad.double().square().sum()
                for p in net.module.parameters()
                if p.requires_grad
            ]
        )
        .sum()
        .sqrt()
        .item()
    )
    require(
        data["loss"]["grad"] > 1
        and data["pre_clip"] != data["post"]["gradients"]
        and abs(norm - 1) <= TOL,
        "global clipping did not activate",
    )
    return dict(data, clipped_norm=norm), row


def participant(*args):
    exercise = bind(cpu.exercise, restore=build, step_at=checked)
    bind(cpu.participant, exercise=exercise)(*args)


def run():
    result = bind(cpu.experiment, participant=participant)(cpu.campaign.ROSTER)
    require(
        result["split"] == "generated"
        and result["ranks"] == 2
        and result["invocations_per_rank"] == 60
        and not result["fused"],
        "synthetic rehearsal only",
    )
    return dict(
        result,
        version="paired-cycle-four-active-clip-cpu-v1",
        incoming_scale=FACTOR,
        clip_threshold=1.0,
        post_clip_norm_tolerance=TOL,
        checked_per_rank=60,
        source=digest([result["source"], sha(Path(__file__))]),
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False, indent=2))
