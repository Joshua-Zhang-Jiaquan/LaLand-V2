"""Optional streamed-row checkpoint variants for the cycle-four AR family."""

from contextlib import nullcontext
from dataclasses import replace

from cycle_four import model
from cycle_three import model as previous
from stream_cast.candidate import _Stream, require

MODES = ("native", "cast", "retain", "both")


class _Retain:
    """The outer segment checkpoint is constructed by the unmodified forward."""

    def _segment(
        self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy
    ):
        if self.training and ck and policy is None:
            require(
                len(ids) == 1 and 0 < ids.size(1) <= 4096 and self.cfg.decoder == "ar",
                "retention study requires one streamed segment up to 4096",
            )
            ck = False
        return super()._segment(
            ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy
        )


class Cast(_Stream, previous.Model):
    """The cast wrapper delegates to the aligned head's original feature slicing."""


class Retain(_Retain, previous.Model):
    """Only the outer segment checkpoint recomputes inside a single group."""


class Both(_Stream, _Retain, previous.Model):
    """One detached BF16 lease per row and retention within replayed segments."""


CLASSES = dict(cast=Cast, retain=Retain, both=Both)


def make(arm, mode, size="tiny", *, ce_chunk=None):
    require(mode in MODES and arm in model.ARMS, "unregistered variant")
    if mode == "native" and ce_chunk is None:
        return model.make(arm, size)
    cfg = model.preset(arm, size)
    if ce_chunk is not None:
        require(size == "tiny" and ce_chunk == 13, "generated CE stress fixture only")
        cfg = replace(cfg, ce_chunk=ce_chunk)
    result = (previous.Model if mode == "native" else CLASSES[mode])(cfg)
    if isinstance(cfg, model.ResidualConfig):
        result.refiner = model.ResidualReader(result.refiner)
    return result.float()


def row_scope(net):
    """Enter under the existing synchronization policy. Exit only after backward."""
    return net.one_row() if isinstance(net, _Stream) else nullcontext()
