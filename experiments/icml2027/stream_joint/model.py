"""Only construct these readers for a matched offline comparison."""

import torch

from confirmation_training.binding import bind
from decoder_layout import model as layout
from stream_c4 import row_scope as row_scope
from stream_cast.candidate import require
from target_offsets import _Selection
from target_offsets import model as indexed


class _Entry(layout._Entry):
    def _segment(self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy):
        # A missing input adapter would silently measure just the decoder change.
        streamed = self.training and torch.is_grad_enabled() and ck and policy is None
        require(
            streamed == isinstance(weight, _Selection),
            "use stream_joint.inputs only for checkpointed streamed training",
        )
        return super()._segment(
            ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy
        )


# Enter the layout scope before retention changes ck. The indexed segment runs
# the original aligned decoder, whose super call goes through layout._Shared.
# Neither parent registers any additional parameters, buffers or children.
class _Native(_Entry, indexed._Indexed, layout._Shared):
    pass


class _Cast(_Entry, indexed._Cast, layout._Shared):
    pass


class _Retain(_Entry, indexed._Retain, layout._Shared):
    pass


class _Both(_Entry, indexed._Both, layout._Shared):
    pass


_build = bind(indexed.make, _CLASSES=dict(native=_Native, cast=_Cast, retain=_Retain, both=_Both))


def make(arm, mode="native", size="tiny", *, ce_chunk=None):
    """Retain the original reader initializer, row scope and checkpointed forward."""
    require(size in ("tiny", "200m"), "unregistered cycle-four size")
    return _build(arm, mode, size, ce_chunk=ce_chunk)
