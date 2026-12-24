"""Read-only validation of local H/L recovery files. No optimizer is instantiated."""

import math

import torch

from .hl_checkpoint import gather, rank
from .hl_model import Pair
from .hl_objective import group_parameters, rates


def check_rng(state, cuda):
    if not isinstance(state, dict) or (not cuda and state.get("cuda") is not None):
        raise ValueError("Wrong RNG devices")
    for name in ("cpu", "cuda") if cuda else ("cpu",):
        value = state.get(name)
        if (
            not torch.is_tensor(value)
            or value.dtype != torch.uint8
            or value.ndim != 1
            or not value.is_contiguous()
        ):
            raise ValueError(f"Invalid {name} RNG state")
        # Never advance or replace a live generator during a check.
        generator = torch.Generator(device=name)
        if value.shape != generator.get_state().shape:
            raise ValueError(f"Wrong {name} RNG state length")
        try:
            generator.set_state(value)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(f"Invalid {name} RNG state") from exc


def local_shapes(groups):
    """Record original parameter views after wrapping, including empty FSDP slices."""
    return [list(p.shape) for g in groups for p in g["params"]]


def check_moments(state, shape, age):
    if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
        raise ValueError("Missing or unexpected AdamW moments")
    step = state["step"]
    if not torch.is_tensor(step) or step.ndim or not step.is_floating_point() or step.item() != age:
        raise ValueError("Wrong AdamW moment step")
    for key in ("exp_avg", "exp_avg_sq"):
        value = state[key]
        if (
            not torch.is_tensor(value)
            or value.dtype != torch.float32
            or list(value.shape) != shape
            or not value.is_contiguous()
        ):
            raise ValueError(f"Wrong AdamW {key} shape or dtype")
        # Bound temporary validation memory even for the tied vocabulary matrix.
        for chunk in value.view(-1).split(1 << 20):
            if not torch.isfinite(chunk).all() or (key == "exp_avg_sq" and (chunk < 0).any()):
                raise ValueError(f"Invalid AdamW {key} values")


def check_optimizer(saved, run, step, cuda):
    opt = saved.get("optimizer")
    groups = opt.get("param_groups") if isinstance(opt, dict) else None
    states = opt.get("state") if isinstance(opt, dict) else None
    shapes = saved.get("param_shapes")
    if not groups or not isinstance(groups, list) or not isinstance(states, dict) or not states:
        raise ValueError("Missing AdamW groups or moments")
    # Reconstruct trainable ownership for the *source* arm. A fork adds H only
    # after the L checkpoint passes these checks.
    with torch.device("meta"):
        expected = group_parameters(Pair(run["config"], run["variant"], run["history"]))
    full = local_shapes(expected)
    sharded = run["layout"]["sharded"]
    if not isinstance(shapes, list) or len(shapes) != len(full) or len(groups) != len(expected):
        raise ValueError("Wrong AdamW parameter layout")
    lr_l, lr_h = rates(step, run["horizon"], run["branch"])
    offset = 0
    for stored, group in zip(groups, expected, strict=True):
        owner = group["owner"]
        age = step if owner == "L" else step - run["branch"]
        ids = list(range(offset, offset + len(group["params"])))
        required = dict(
            params=ids,
            owner=owner,
            weight_decay=group["weight_decay"],
            lr=lr_l if owner == "L" else lr_h,
            betas=(0.9, 0.999),
            eps=1e-8,
            amsgrad=False,
            maximize=False,
            capturable=False,
            differentiable=False,
            fused=cuda,
        )
        if (
            not isinstance(stored, dict)
            or any(stored.get(k) != v for k, v in required.items())
            or stored.get("foreach") is not None
            or stored.get("decoupled_weight_decay", True) is not True
        ):
            raise ValueError("Wrong AdamW parameter group or hyperparameters")
        for i in ids:
            shape = shapes[i]
            if (
                not isinstance(shape, list)
                or any(type(n) is not int or n < 0 for n in shape)
                or (sharded and (len(shape) != 1 or shape[0] > math.prod(full[i])))
                or (not sharded and shape != full[i])
            ):
                raise ValueError("Invalid AdamW parameter shape")
            if math.prod(shape) or i in states:
                check_moments(states.get(i), shape, age)
        offset += len(ids)
    if any(type(i) is not int or not 0 <= i < offset for i in states):
        raise ValueError("Extraneous AdamW state")
    return [math.prod(shape) for shape in full]


def check_shards(shapes, totals):
    """Every eight-way shard group must reconstruct each trainable tensor once."""
    sizes = gather([math.prod(s) for s in shapes])
    if len(sizes) not in (8, 16):
        raise ValueError("Wrong optimizer shard count")
    for first in range(0, len(sizes), 8):
        parts = sizes[first : first + 8]
        if [sum(x) for x in zip(*parts, strict=True)] != totals or parts != sizes[:8]:
            raise ValueError("Inconsistent AdamW shard coverage")


def consumed(run, corpus, step, parent):
    prefix = sum(x["positions"] for x in run.get("extension", {}).get("ancestors", []))
    if parent:
        return prefix
    return prefix + corpus.exposure(0, step - run["origin"])["positions"]


def check_rank(saved, prior, tokens):
    run = prior["run"]
    step = prior["step"]
    if type(saved.get("rank")) is not int or saved["rank"] != rank():
        raise ValueError("Wrong recovery rank")
    if type(saved.get("tokens")) is not int or saved["tokens"] != tokens or tokens <= 0:
        raise ValueError("Token count disagrees with consumed ledger positions")
    cuda = run["target"].get("device") != "cpu"
    check_rng(saved.get("rng"), cuda)
    return check_optimizer(saved, run, step, cuda)
