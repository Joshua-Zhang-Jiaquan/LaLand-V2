"""Measure the same generated D2 pair as state_direct.probe, with the direct head in both arms."""

from collections import Counter
import json

import torch
from confirmation_training.binding import bind
from stream_cast.candidate import require
import state_direct
from state_direct import probe

from . import make, row_scope


class Edges(probe.Edges):
    def __init__(self, net):
        super().__init__(net)
        self.derivatives = Counter()
        self.products = {}
        self.empty_products = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = super().__torch_dispatch__(func, types, args, kwargs)
        if self.backward and func is torch.ops.aten.mm.default and out.shape == self.shape:
            n = args[0].size(1)
            require(out.dtype == torch.bfloat16 and args[1].size(0) == n, "wrong table derivative")
            # Some unrelated mixer products share this shape. Require that
            # the result storage feeds a real padded-gradient allocation.
            self.products[out.data_ptr()] = n
            self.empty_products += int(n == 0)
        elif (
            self.backward
            and func is torch.ops.aten.new_empty.default
            and args[0].shape == self.shape
            and out.shape == self.full
            and out.dtype == torch.float32
        ):
            n = self.products.pop(args[0].data_ptr())
            self.derivatives["empty" if n == 0 else "nonempty"] += 1
        return out

    def report(self, counts, skip):
        n = self.derivatives.total()
        size = self.full[0] * self.full[1] * 4
        require(
            self.calls == [1, 0]
            and counts.casts == counts.backward == 1
            and counts.forward == self.ops[0]["vocabulary_shape_mm"] == 5
            and counts.replay == self.ops[1]["vocabulary_shape_mm"] == 5
            and self.edges == Counter(direct=n, direct_copy=n, tail_zero=n, result_bytes=n * size)
            and self.prefix_ptr is self.direct_ptr is None
            and self.empty_products == self.derivatives["empty"]
            and (self.derivatives["empty"] == 0 if skip else n == counts.forward),
            f"unexpected projection trace {self.edges} / {self.derivatives}",
        )
        return dict(
            projections=counts.forward,
            replay=counts.replay,
            table_casts=self.calls,
            empty_derivatives=self.derivatives["empty"],
            nonempty_derivatives=self.derivatives["nonempty"],
            fp32_result_bytes=self.edges["result_bytes"],
            bf16_result_bytes=n * self.shape[0] * self.shape[1] * 2,
        )


def compare():
    # Reuse the exact fixture, objective, accumulation and gradient checks.
    pair = bind(
        probe.compare, state_speed=state_direct, make=make, row_scope=row_scope, Edges=Edges
    )()
    return dict(state_direct=pair["state_speed"], state_empty=pair["state_direct"])


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, sort_keys=True))
