"""Generated CPU students with one fresh, directly padded FP32 derivative per CE tile."""

from collections import Counter
from contextlib import contextmanager
from types import MethodType

import state_speed
from projection_grad.candidate import _Head
from stream_cast.candidate import require

__all__ = ["make", "row_scope"]


def _ce(self, h, y, cache=None):
    # Match cycle_three.Model._ce. Keep the two pages of adjustment channels
    # on the original h used by copy_head.loss, out of the vocabulary GEMM.
    c = self.cfg
    require(
        h.device.type == "cpu" and h.ndim == 2 and h.size(-1) == c.d_model + 2 * c.page_size,
        "expected CPU aligned features",
    )
    return _Head._ce(self, h[..., : c.d_model], y, cache)


def make(arm, size="tiny"):
    """Change one method on a fresh student, preserving the original reader and row dispatch."""
    require(size == "tiny", "generated tiny CPU comparison only")
    net = state_speed.make(arm, size)
    net.witness = Counter()
    net._ce = MethodType(_ce, net)
    return net


@contextmanager
def row_scope(net):
    require(
        net._ce.__func__ is _ce
        and net._ce.__self__ is net
        and net.table.weight.device.type == "cpu",
        "expected a direct CPU student",
    )
    start = net.witness["backward"]
    with state_speed.row_scope(net) as counts:
        yield counts
    require(
        net.witness["backward"] - start == counts.forward > 0,
        "expected one padded derivative per original projection",
    )
