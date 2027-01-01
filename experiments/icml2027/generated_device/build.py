"""A generated student and frozen teacher, both initialized from scratch."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import distributed as dist

import model as legacy
from architecture import build_model, preset
from cycle_four import replay
from generated_step.rows import SEED
from state_device import Candidate
from state_loop import model
from state_measure import PARAMS, TRAINABLE, FROZEN
from state_observe import teacher_hash
from training import train
from vocab_qualify.protocol import check

from .audit import fresh


@dataclass
class Machine:
    ddp: object
    opt: object
    teacher: object
    teacher_pin: str
    initial: dict
    candidate: bool


def _models(device, candidate):
    tiny = device.type == "cpu"
    size = "tiny" if tiny else "200m"
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(SEED)
        teacher = (
            (
                build_model(preset("tiny"))
                if tiny
                else legacy.LaLaLanD(legacy.pilot(True))
            )
            .float()
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        torch.default_generator.manual_seed(SEED)
        if candidate:
            net = Candidate(
                arm="D2",
                size=size,
                width=256 if tiny else 131072,
                device=device,
                mode="cpu_mirror" if tiny else "cuda_bf16",
            ).make()
        else:
            net = model.make("D2", size).to(device)
    check(
        net.cfg == model.preset("D2", size)
        and teacher.cfg.d_model == (net.cfg.teacher_dim or net.cfg.d_model)
        and teacher.cfg.text_vocab == net.cfg.text_vocab
        and teacher.cfg.mask_id == net.cfg.mask_id
        and not train.Targets(net.cfg, teacher, None).labels,
        "generated teacher mismatch",
    )
    if not tiny:
        check(
            sum(p.numel() for p in teacher.parameters()) == FROZEN
            and sum(p.numel() for p in net.parameters()) == PARAMS
            and sum(p.numel() for p in net.parameters() if p.requires_grad)
            == TRAINABLE,
            "unexpected model sizes",
        )
    return teacher, net.train()


def save(machine, directory):
    """Write only to an anonymous, caller-owned temporary directory, after rank consensus."""
    path = Path(directory) / "update-one.pt"
    if dist.get_rank() == 0:
        with path.open("xb") as f:
            torch.save((machine.ddp.module.state_dict(), machine.opt.state_dict()), f)
    dist.barrier()


def build(device, candidate, directory=None):
    teacher, net = _models(device, candidate)
    opt = train.optimizer(net, device.type == "cuda")
    frozen = train.consensus(teacher_hash(teacher))
    if directory is not None:
        weights, groups = torch.load(
            Path(directory) / "update-one.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        net.load_state_dict(weights, strict=True)
        opt.load_state_dict(groups)
        del weights, groups
    initial = fresh(net, opt, int(directory is not None))
    check(
        device.type == "cpu" or initial["trainable"] == 237,
        "unexpected trainable tensor count",
    )
    ddp = replay.fixed_ddp(
        net,
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        bucket_cap_mb=64,
        device_ids=[device.index] if device.type == "cuda" else None,
    )
    return Machine(ddp, opt, teacher, frozen, initial, candidate)
