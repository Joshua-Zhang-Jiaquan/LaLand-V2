"""Rank-local training only. Evaluation uses the original model and inputs."""

from hashlib import sha256
from struct import pack
from types import MethodType

import torch
from architecture.refinement import Refinement
from confirmation_schedule import latent, runtime, plan
from data import check
from training import objective, train

from .binding import bind


def attach_noise(model, schedule):
    """Give just this student's training forward a private Philox dependency."""
    if model.cfg.refinement != "diffusion":
        return
    refiner = model.refiner
    check(type(refiner) is Refinement and "forward" not in vars(refiner), "unexpected refiner")
    check(refiner.target_basis.device == refiner.project.weight.device, "teacher basis placement")
    original = Refinement.forward
    train_forward = bind(original, gaussian=latent.gaussian)
    origin = schedule.root("latent")

    def forward(self, plan, bank, clean, past, seeds, offset, teacher, rounds=None):
        if not self.training:
            return original(self, plan, bank, clean, past, seeds, offset, teacher, rounds)
        check(
            teacher is not None
            and not teacher.requires_grad
            and isinstance(seeds, (tuple, list))
            and all(origin <= k < origin + latent.STRIDE for k in seeds),
            "frozen teacher and registered latent keys required",
        )
        return train_forward(self, plan, bank, clean, past, seeds, offset, teacher, rounds)

    refiner.forward = MethodType(forward, refiner)


def student(recipe, schedule, policy, device):
    from long_training.policy import build

    check(schedule.accepts(recipe), "wrong student")
    torch.manual_seed(schedule.root("initialization"))
    with torch.device(device):
        model = build(recipe, policy)
    attach_noise(model, schedule)
    return model


def address(schedule, part, step):
    """Commit the exact ordered physical slice and both global stochastic intervals."""
    b = part.batch
    start = (step - part.start) * b
    check(0 <= start < len(part.indices), "unknown physical slice")
    keys = (schedule.row_key(k, step, 0) for k in ("corruption", "latent"))
    data = pack(
        f"<{6+b}I", step, part.start, part.width, b, *keys, *part.indices[start : start + b]
    )
    return sha256(data).hexdigest()


def history(schedule, stop):
    """Regenerate all absolute addresses without reading a token or a held-out case."""
    check(type(stop) is int and 0 <= stop <= len(plan.STEPS), "wrong training endpoint")
    for start, _, _, count in plan.PARTS:
        if start > stop:
            break
        part = schedule.bundle(start)
        for step in range(start, min(start + count, stop + 1)):
            yield address(schedule, part, step)


class Update:
    """Preserve native DDP, optimizer, loss and profiler bytecode for every width."""

    def __init__(self, schedule, rank):
        check(type(rank) is int and 0 <= rank < 8, "wrong local rank")
        self.schedule = schedule
        self.rank = rank
        self.active = None
        backward = bind(train.backward, inputs=self.inputs)
        self.native = bind(train.update, backward=backward)

    def inputs(self, bundle, begin, indices, step, device, recipe):
        current, start, cursor, remaining = self.active
        check(
            bundle is current
            and begin == start
            and step == cursor
            and remaining
            and remaining.pop(0) == indices,
            "wrong DDP placement or repeated read",
        )
        return runtime.inputs(bundle, begin, indices, step, device, recipe)

    def __call__(self, net, opt, bundle, begin, width, batch, step, device, recipe, extra, trace):
        check(
            self.active is None
            and isinstance(bundle, runtime.OrderedBundle)
            and self.schedule == bundle.schedule
            and self.schedule.accepts(recipe)
            and (width, batch)
            == (bundle.part.width, bundle.part.batch)
            == plan.STEPS[step - 1][1:]
            and begin == (step - bundle.part.start) * batch
            and extra is not None,
            "wrong update identity",
        )
        packed = recipe.policy is not None and batch == 32 and width == 16384
        groups = objective.placements(bundle.rows[begin : begin + batch], self.rank, 8, packed)
        self.active = (bundle, begin, step, groups)
        try:
            metrics = self.native(
                net, opt, bundle, begin, width, batch, step, device, recipe, extra, trace
            )
            check(
                not groups and metrics["packed"] == (recipe.policy if packed else None),
                "incomplete rank input or wrong packing",
            )
            metrics["input_sha256"] = address(self.schedule, bundle.part, step)
            return metrics
        finally:
            self.active = None
