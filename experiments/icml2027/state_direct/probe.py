"""Tiny CPU paired counts for the vocabulary derivative inside a complete student row."""

from collections import Counter
import json
import os

import torch

import state_speed
from state_loop import recipe
from state_speed.tests.test_speed import fixture
from stream_c4.audit import Audit
from stream_cast.candidate import require
from stream_cast.replay import exact, gradients
from stream_outer.audit import _measure
from training import objective
from . import make, row_scope


class Edges(Audit):
    """Count eager ATen results using the two distinct table shapes and dtypes."""

    def __init__(self, net):
        super().__init__(net)
        self.full = tuple(net.table.weight.shape)
        self.edges = Counter()
        self.prefix_ptr = None
        self.direct_ptr = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = super().__torch_dispatch__(func, types, args, kwargs)
        if self.backward:
            aten = torch.ops.aten
            if func in (aten._to_copy.default, aten.slice_backward.default, aten.new_empty.default):
                src = args[0]
                if src.shape == self.shape and out.dtype == torch.float32:
                    if (
                        func is aten._to_copy.default
                        and src.dtype == torch.bfloat16
                        and out.shape == self.shape
                    ):
                        require(self.prefix_ptr is None, "ambiguous active FP32 gradient")
                        self.prefix_ptr = out.data_ptr()
                        self.add("active_cast", out)
                    elif (
                        func is aten.slice_backward.default
                        and src.dtype == torch.float32
                        and out.shape == self.full
                    ):
                        require(self.prefix_ptr == src.data_ptr(), "wrong gradient prefix")
                        self.prefix_ptr = None
                        self.add("slice_backward", out)
                    elif (
                        func is aten.new_empty.default
                        and src.dtype == torch.bfloat16
                        and out.shape == self.full
                    ):
                        require(self.direct_ptr is None, "uninitialized direct gradient")
                        self.direct_ptr = out.data_ptr()
                        self.add("direct", out)
            elif self.direct_ptr is not None and func is aten.copy_.default:
                dst, src = args[:2]
                require(
                    dst.data_ptr() == self.direct_ptr
                    and dst.dtype == torch.float32
                    and dst.shape == src.shape == self.shape
                    and src.dtype == torch.bfloat16,
                    "missing direct BF16 to FP32 copy",
                )
                self.edges["direct_copy"] += 1
            elif self.direct_ptr is not None and func is aten.zero_.default:
                tail = args[0]
                rows, dim = self.shape
                require(
                    tail.data_ptr() == self.direct_ptr + 4 * rows * dim
                    and tail.shape == (self.full[0] - rows, dim)
                    and tail.dtype == torch.float32,
                    "did not zero only the padding",
                )
                self.direct_ptr = None
                self.edges["tail_zero"] += 1
        return out

    def add(self, kind, out):
        require(out.is_contiguous(), "unexpected vocabulary derivative layout")
        self.edges[kind] += 1
        self.edges["result_bytes"] += out.numel() * out.element_size()

    def report(self, counts, direct):
        n = counts.forward
        rows, dim = self.shape
        expected = dict(
            active_cast=0 if direct else n,
            slice_backward=0 if direct else n,
            direct=n if direct else 0,
            direct_copy=n if direct else 0,
            tail_zero=n if direct else 0,
            result_bytes=4 * n * dim * (self.full[0] + (0 if direct else rows)),
        )
        require(
            self.calls == [1, 0]
            and counts.casts == counts.backward == 1
            and counts.bytes == 2 * rows * dim
            and n == self.ops[0]["vocabulary_shape_mm"] > 0
            and counts.replay == self.ops[1]["vocabulary_shape_mm"]
            and self.edges == Counter(expected)
            and self.prefix_ptr is self.direct_ptr is None,
            f"check eager edge counts {self.edges} / {counts} / {self.ops}",
        )
        return dict(
            projections=n,
            replay_projections=counts.replay,
            table_casts=self.calls,
            cast_bytes=counts.bytes,
            **{k: self.edges[k] for k in expected},
        )


def compare():
    require(
        torch.get_num_threads() == 1 and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "one CPU thread only",
    )
    data, teacher = fixture(2)
    cfg = recipe.Recipe(**recipe.design("D2"))
    batch = objective.Batch.from_rows(data.rows, 288)
    work = {}
    for direct in (False, True):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            net = (make if direct else state_speed.make)("D2")
        rows, result = {}, []
        for members in objective.placements(data.rows, 0, 2, False):
            (i,) = members
            args, linked, seeds = objective.inputs(data, 0, members, 2, torch.device("cpu"), cfg)
            targets = args[-1].sum().item()
            meter = Edges(net)
            scope = row_scope if direct else state_speed.row_scope
            with scope(net) as lease, _measure(net, meter):
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    out = net(*args, segment=64, group=2, seeds=seeds, teacher=teacher[i : i + 1])
                    loss, stats = objective.combine(out, linked, batch, cfg, 2)
                meter.backward = True
                loss.backward()
            require(
                lease.forward == 5 and targets == (11 if linked.item() else 288), "row coverage"
            )
            rows["linked" if linked.item() else "plain"] = meter.report(lease, direct)
            result.append([v.detach() for v in (*out, loss, stats)])
        result.append(gradients(net))
        if direct:
            exact(reference, result, "measured two-row accumulation")
        else:
            reference = result
        work["state_direct" if direct else "state_speed"] = rows
    return work


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, sort_keys=True))
