"""Opt-in CPU path for the streamed fixed-condition students. No trainer entry point."""

from collections import Counter
from dataclasses import dataclass, fields
from types import MethodType

import torch

import state_direct
import state_empty
import state_joint
from state_loop import model, recipe as registered
from stream_cast.candidate import require
import stream_joint
from stream_outer.geometry import check
from target_offsets import _Row
from training.config import STEPS

__all__ = ["describe", "inputs", "make", "row_scope"]

row_scope = state_empty.row_scope
_WIDTHS = {"tiny": (256, 288), "200m": (131072, 262144, 524288)}


def _config(arm, size):
    require(
        type(arm) is str and arm in model.ARMS and type(size) is str and size in _WIDTHS,
        "unknown state student",
    )
    c = model.preset(arm, size)
    expected = (640, 248320, 248070, 256, 28) if size == "200m" else (32, 100, 96, 16, 4)
    require(
        (c.d_model, c.vocab_size, c.text_vocab, c.embed_width, c.encoder_layers + c.denoiser_layers)
        == expected
        and c.ce_chunk == 256
        and c.teacher_supervision
        and (c.teacher_dim or c.d_model) == c.d_model
        and c.query_mode == "fixed"
        and c.alignment
        and c.decoder == "ar"
        and c.rounds == int(arm[1])
        and c.dynamics == ("ddim" if arm[0] == "D" else "residual"),
        "changed state preset",
    )
    return c


def describe(arm, width, *, size="200m", segment=4096, group=16, ce_tile=256):
    """Check a proposed shape without constructing any model or tensors."""
    c = _config(arm, size)
    check(size, width, segment, group, ce_tile)
    require(
        width in _WIDTHS[size] and ce_tile == c.ce_chunk and width <= c.max_seq,
        "unregistered row or tile",
    )
    cuts, tail = divmod(width, segment)
    require(tail == 0 or size == "tiny", "partial production segment")
    return dict(
        segments=cuts + bool(tail),
        groups=(cuts + bool(tail) + group - 1) // group,
        ordinary_tiles=cuts * ((segment + ce_tile - 1) // ce_tile)
        + (tail + ce_tile - 1) // ce_tile,
        table=(c.vocab_size, c.embed_width),
        teacher=(1, width, c.d_model),
        max_logits=(min(segment, ce_tile), c.text_vocab),
    )


def _recipe(c, step, width):
    require(
        type(step) is int and 1 <= step <= len(STEPS) and type(width) is int,
        "invalid step or width",
    )
    tiny = width in _WIDTHS["tiny"]
    arm = getattr(c, "arm", None)
    size = "tiny" if tiny else "200m"
    _config(arm, size)
    if not tiny:
        require(
            type(c) is registered.Recipe and step <= c.steps and STEPS[step - 1][1:] == (width, 16),
            "wrong state recipe or stage",
        )
    expected = registered.design(arm, c.steps)
    if tiny:
        expected["stream"] = {"256": [64, 2], "288": [64, 2]}
    # Frozen recipes contain mutable dictionaries. Check their current contents.
    require(
        registered.digest({k: getattr(c, k, None) for k in expected})
        == registered.digest(expected),
        "changed state recipe",
    )
    segment, group = c.stream.get(str(width), [4096, 16])
    describe(arm, width, size=size, segment=segment, group=group)
    return size, segment


@dataclass(frozen=True, slots=True, eq=False)
class _Bound(_Row):
    arm: str
    seeds: tuple


def inputs(bundle, begin, indices, step, device, recipe):
    """Plan one row from the same CPU mask and bind it to the recipe and row seed."""
    require(
        len(indices) == 1
        and type(indices[0]) is int
        and type(begin) is int
        and begin >= 0
        and type(step) is int
        and 1 <= step <= len(STEPS)
        and torch.device(device).type == "cpu",
        "one CPU row required",
    )
    if type(recipe) is registered.Recipe:
        width, batch = STEPS[step - 1][1:]
        _, segment = _recipe(recipe, step, width)
    else:
        # Reject a changed production recipe before asking for a row.
        _, segment = _recipe(recipe, step, 256)
        width, batch = None, 4
    require(0 <= indices[0] < batch, "invalid member")
    tensors, linked, seeds = stream_joint.inputs(bundle, begin, indices, step, device, recipe)
    ids, mask, t, row = tensors
    require(
        (ids.size(1) in _WIDTHS["tiny"] if width is None else ids.size(1) == width)
        and type(row) is _Row
        and row.segment == segment,
        "missing target plan or wrong width",
    )
    bound = _Bound(
        row.weight, row.segment, row.bounds, row.index, row.versions, recipe.arm, tuple(seeds)
    )
    plan = state_joint._Plan(bound, tuple((x, x._version) for x in tensors[:3]))
    return (ids, mask, t, plan), linked, seeds


def _forward(
    self,
    ids,
    mask,
    t,
    weight,
    segment=4096,
    group=16,
    ck=True,
    policy=None,
    evidence=None,
    teacher=None,
    seeds=None,
):
    arm, mode, size, bypass, registered_cfg = self._study
    expected = _config(arm, size)
    require(
        mode == "both"
        and bypass is True
        and type(self.cfg) is type(expected)
        and self.cfg == registered_cfg == expected
        and all(
            type(getattr(self.cfg, f.name)) is type(getattr(expected, f.name))
            for f in fields(expected)
        ),
        "changed student configuration",
    )
    spec = describe(
        arm, ids.size(1), size=size, segment=segment, group=group, ce_tile=self.cfg.ce_chunk
    )
    require(
        type(weight) is state_joint._Plan
        and type(weight.row) is _Bound
        and weight.row.arm == arm
        and type(seeds) is list
        and len(seeds) == 1
        and type(seeds[0]) is int
        and tuple(seeds) == weight.row.seeds
        and ids.device.type == "cpu"
        and self.table.weight.shape == spec["table"]
        and teacher is not None
        and teacher.device == ids.device
        and teacher.shape == spec["teacher"]
        and teacher.dtype in (torch.float32, torch.bfloat16)
        and not teacher.requires_grad,
        "mismatched plan, table, teacher or seeds",
    )
    return state_joint._Student.forward(
        self, ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds
    )


def make(arm, size="tiny"):
    """Explicit construction only. Use describe for metadata-only shape checks."""
    expected = _config(arm, size)
    require(torch.get_default_device().type == "cpu", "CPU construction only")
    net = state_joint._speed(arm, size)
    require(type(net) is state_joint._Student and net.cfg == expected, "changed joint reader")
    # Install the two existing instance methods around the same joint reader.
    net.witness = Counter()
    net._ce = MethodType(state_direct._ce, net)
    net.forward = MethodType(_forward, net)
    return state_empty._install(net)
