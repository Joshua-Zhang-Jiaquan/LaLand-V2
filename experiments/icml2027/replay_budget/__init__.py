"""Generated CPU only. Compose the joint input and layout path with outer replay control."""

from contextlib import contextmanager

from confirmation_training.binding import bind
from stream_c4 import row_scope as row_scope
from stream_cast.candidate import require
from stream_joint import inputs as inputs
from stream_joint import model as joint
from stream_outer import model as outer
from target_offsets import _Row
from target_offsets import model as indexed


class _Typed(_Row):
    """Expose the actual weight type to the outer guard without duplicating any tensors."""

    __slots__ = ()

    @property
    def dtype(self):
        return self.weight.dtype


def _dispatch(owner, *args):
    # Preserve the caller, bound-method and prefix checks for the joint segment.
    guard = outer._Dispatch(owner, *args)
    require(type(owner)._segment is joint._Entry._segment, "unexpected joint entry")
    guard.method = joint._Entry._segment
    return guard


class _Control(outer._Outer):
    def forward(self, ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds):
        require(
            ids.device.type == self.table.weight.device.type == "cpu"
            and type(weight) is _Row
            and segment == weight.segment,
            "expected generated CPU indexed row",
        )
        row = _Typed(weight.weight, segment, weight.bounds, weight.index, weight.versions)
        return _forward(
            self, ids, mask, t, row, segment, group, ck, policy, evidence, teacher, seeds
        )


class _Cast(joint._Cast, _Control):
    pass


class _Both(joint._Both, _Control):
    pass


_CLASSES = dict(cast=_Cast, both=_Both)
_forward = bind(outer._Outer.forward, _CLASSES=_CLASSES, _Dispatch=_dispatch)
_build = bind(indexed.make, _CLASSES=_CLASSES)
observe = contextmanager(bind(outer.observe.__wrapped__, _CLASSES=_CLASSES))


def make(arm, *, bypass, retain):
    """Hold the cast lease, decoder layout and target offsets fixed in all four cells."""
    require(type(bypass) is type(retain) is bool, "two explicit Boolean switches required")
    mode = "both" if retain else "cast"
    net = _build(arm, mode, "tiny", ce_chunk=13)
    net._study = (arm, mode, "tiny", bypass, net.cfg)
    return net
