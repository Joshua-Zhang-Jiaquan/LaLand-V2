"""Tiny generated state students with planned CE targets and a shared causal layout."""

from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from confirmation_training.binding import bind
from decoder_layout import model as layout
import state_direct
import state_empty
import state_speed
import stream_state
from stream_cast.candidate import require
import stream_joint
from target_offsets import _Row, _Selection
from target_offsets.model import _Indexed

__all__ = ["inputs", "make", "row_scope", "observe"]
row_scope = state_empty.row_scope


@dataclass(frozen=True, slots=True, eq=False)
class _Plan:
    """Keep the immutable row paired with its original ids, mask and time tensors."""

    row: _Row
    originals: tuple

    @property
    def dtype(self):
        return self.row.weight.dtype

    @property
    def shape(self):
        return self.row.shape

    def __getitem__(self, key):
        return self.row[key]


def inputs(bundle, begin, indices, step, device, recipe):
    require(len(indices) == 1 and torch.device(device).type == "cpu", "one generated CPU row")
    tensors, linked, seeds = stream_joint.inputs(bundle, begin, indices, step, device, recipe)
    ids, mask, t, row = tensors
    require(
        type(row) is _Row and row.segment == 64 and ids.size(1) in (256, 288), "wrong input recipe"
    )
    plan = _Plan(row, tuple((x, x._version) for x in tensors[:3]))
    return (ids, mask, t, plan), linked, seeds


class _Rows(state_speed._Groups):
    def forward(self, ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds):
        require(
            type(weight) is _Plan
            and segment == weight.row.segment
            and all(
                x is original and x._version == version
                for x, (original, version) in zip((ids, mask, t), weight.originals, strict=True)
            ),
            "expected unchanged state_joint.inputs for this row",
        )
        return _forward(
            self, ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds
        )


class _Student(stream_state.CLASSES["both"], _Rows, _Indexed, layout._Shared):
    def _segment(self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy):
        # The cycle-four layout entry forbids a teacher. The state dispatcher
        # has already checked the detached teacher and carry before checkpointing.
        require(
            self.training
            and torch.is_grad_enabled()
            and ck is True
            and type(weight) is _Selection
            and teacher is not None
            and not teacher.requires_grad
            and evidence is policy is None,
            "expected indexed teacher-supervised replay",
        )
        token = layout._active.set(self)
        try:
            return super()._segment(
                ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy
            )
        finally:
            layout._active.reset(token)


class _Dispatch(state_speed._Dispatch):
    def __init__(self, *args):
        super().__init__(*args)
        self.method = _Student._segment


_forward = bind(state_speed._Groups.forward, _Student=_Student, _Dispatch=_Dispatch)
_classes = {"both": _Student}
_build = bind(state_speed._build, CLASSES=_classes)
_speed = bind(state_speed.make, _build=_build)
_direct = bind(state_direct.make, state_speed=SimpleNamespace(make=_speed))
observe = contextmanager(bind(state_speed.observe.__wrapped__, _CLASSES=_classes))


def make(arm, size="tiny"):
    return state_empty._install(_direct(arm, size))
