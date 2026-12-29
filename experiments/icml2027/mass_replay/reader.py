"""A one-row experiment. Keep the native prefix, replay only sensitive background reads."""

from collections import Counter
from itertools import chain
from types import SimpleNamespace

import torch
from architecture import archive, memory
import model
from positive_online.prefix import _addresses, _inputs
from positive_tile import TiledPrefix


def flagged(state, old, tokens):
    """A relative, pre-clamp condition on nonempty backgrounds only."""
    with torch.no_grad():
        if not (torch.isfinite(state).all() and torch.isfinite(old).all()):
            raise ValueError("nonfinite native background")
        residual, before = state[..., -1], old[..., -1]
        small = (residual <= before * (1 / 16)).any(dim=(-1, -2))
        return torch.nonzero((tokens > 0) & small, as_tuple=True)[1]


class Adaptive:
    """Append a contiguous series of even-sized cuts. Raw caller tensors must stay immutable.

    A single live stream owns its history. Discard it after the final forward or on error.
    The correction has a first derivative. Crossing the decision boundary is discontinuous.
    """

    def __init__(self):
        self.calls = self.repairs = 0
        self.work = Counter()
        self._tree = TiledPrefix(chunk=16, tile=32, mode="batch")
        self._pending = []
        self._keys = self._values = self._past = self._spec = None

    def step(self, k, v, chosen, *, forget=None, write=None):
        spec = (
            _inputs(k, v, forget, write),
            torch.is_grad_enabled(),
            torch.is_inference_mode_enabled(),
        )
        n = k.size(1)
        if (
            k.size(0) != 1
            or not n
            or n % 2
            or chosen is None
            or chosen.shape != (1, n // 2, 2)
            or (self._spec is not None and self._spec != spec)
            or (forget is not None and (forget < 0.8).any())
            or (write is not None and (write <= 0).any())
        ):
            raise ValueError("need one consistent even stream, forget >= 0.8 and positive writes")
        start = 2 * self.calls
        pos = torch.arange(start, start + n, 2)
        _, ids = _addresses(1, start + n, pos, chosen, True, False)
        with model.fp32(k):
            keys, values = archive.Pages.append(self._keys, k), archive.Pages.append(
                self._values, v
            )
            scan = memory.scan(model.state_of(k, v), forget, write, past=self._past)
            state, rk, rv, valid, tokens = memory.partition(
                scan, pos, chosen, keys, values, "surviving"
            )
            ix = flagged(state, scan.old, tokens)
            part = (k, v, forget, write)
            if len(ix):
                tree = self._tree
                prior = tree.size
                # Append each immutable cut to the positive tree at most once. The tile
                # planner clips every selected interval to its own causal query boundary.
                for a, b, f, w in chain(self._pending, (part,)):
                    tree = tree.append(a, b, forget=f, write=w)
                if tree.size != start + n:
                    raise RuntimeError("gap in positive history")
                fix = tree.read(pos[ix], chosen[:, ix])
                if (
                    not torch.equal(fix.ids, ids[:, ix])
                    or not torch.equal(fix.tokens, tokens[:, ix])
                    or not torch.isfinite(fix.state).all()
                ):
                    raise RuntimeError("invalid repaired read")
                state = state.index_copy(1, ix, fix.state)
                self._tree = tree
                self._pending.clear()
                self.work.update(fix.work)
                self.work["repair_cuts"] += 1
                self.work["summary_input_pages"] += tree.size - prior
                self.work["max_catchup_pages"] = max(
                    self.work["max_catchup_pages"], tree.size - prior
                )
            else:
                self._pending.append(part)

        self._spec, self._keys, self._values = spec, keys, values
        self._past = SimpleNamespace(
            full=scan.final, prior=scan.prior, history=scan.history, delay=scan.delay
        )
        self.calls += len(pos)
        self.repairs += len(ix)
        self.work["cuts"] += 1
        self.work["empty"] += int((tokens == 0).sum())
        return state, rk, rv, valid, tokens
