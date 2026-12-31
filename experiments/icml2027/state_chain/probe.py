"""Reconstruct actual table contributions in eager backward order on generated rows."""

import json
import os

import torch
from torch.nn.functional import pad
import state_joint
from state_joint.audit import settings
from state_speed.tests.test_speed import fixture
from stream_c4.audit import Audit
from stream_cast.candidate import require
from stream_cast.replay import exact, gradients
from stream_outer.audit import _measure
from training import objective
from . import make, row_scope


class Writes(Audit):
    def __init__(self, net):
        super().__init__(net)
        self.full = net.table.weight.shape
        self.contributions = []
        self.ptr = None
        self.copies = self.adds = self.merges = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = super().__torch_dispatch__(func, types, args, kwargs)
        if not self.backward:
            return out
        aten = torch.ops.aten
        if (
            func in (aten.add.Tensor, aten.add_.Tensor)
            and args[0].shape == self.full
            and isinstance(args[1], torch.Tensor)
            and args[1].shape == self.full
            and args[0].dtype == args[1].dtype == torch.float32
        ):
            self.merges += 1
        if func is aten.embedding_dense_backward.default and out.shape == self.full:
            self.contributions.append(("E", out.detach().clone()))
        if (
            func is aten.new_empty.default
            and args[0].shape == self.shape
            and args[0].dtype == torch.bfloat16
            and out.shape == self.full
            and out.dtype == torch.float32
        ):
            require(self.ptr is None, "missing prefix write")
            self.ptr = out.data_ptr()
            self.contributions.append(
                ("C", pad(args[0].float(), (0, 0, 0, len(out) - len(args[0]))))
            )
        if self.ptr is not None and func in (aten.copy_.default, aten.add.out):
            require(
                out.data_ptr() == self.ptr
                and out.shape == self.shape
                and out.dtype == torch.float32
                and args[1].dtype == torch.bfloat16,
                "wrong prefix write",
            )
            self.copies += int(func is aten.copy_.default)
            self.adds += int(func is aten.add.out)
            self.ptr = None
        return out

    def check(self, table, order):
        parts = self.contributions
        tiles = [x for k, x in parts if k == "C"]
        require(self.copies + self.adds == len(tiles) and self.ptr is None, "missing table result")
        if order == "ce_only":
            # The grouped head reaches the leaf only at its first forward link.
            last = max(i for i, (k, _) in enumerate(parts) if k == "C")
            terms = [x for k, x in parts[:last] if k == "E"]
            terms += [sum(tiles[1:], tiles[0])] + [x for k, x in parts[last + 1 :]]
        else:
            terms = [x for _, x in parts]
        exact(table, sum(terms[1:], terms[0]), "reconstructed table order")
        return dict(
            order="".join(k for k, _ in parts),
            active_copies=self.copies,
            full_adds=self.merges,
            active_adds=self.adds,
            explicit_copy_bytes=self.copies * 4 * self.shape[0] * self.shape[1],
            fresh_result_bytes=len(tiles) * 4 * self.full[0] * self.full[1],
        )


def gradients_for(order, sample, i):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        net = state_joint.make("D2") if order == "direct" else make("D2", order=order)
    cfg = settings("D2")
    data, teacher = sample
    batch = objective.Batch.from_rows(data.rows, teacher.size(1))
    row, flag, seeds = state_joint.inputs(data, 0, [i], 2, torch.device("cpu"), cfg)
    scope = state_joint.row_scope if order == "direct" else row_scope
    meter = Writes(net)
    with scope(net), _measure(net, meter):
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            out = net(*row, segment=64, group=2, seeds=seeds, teacher=teacher[i : i + 1])
            loss, stats = objective.combine(out, flag, batch, cfg, 1)
        meter.backward = True
        loss.backward()
    result = gradients(net)
    table = result.pop("table.weight")
    return (
        ([x.detach() for x in (*out, loss, stats)], result, meter.contributions),
        table,
        meter.check(table, order),
    )


def compare():
    require(
        torch.get_num_threads() == 1 and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "single CPU only",
    )
    result = {}
    sample = fixture(2)
    for i, name in ((1, "ordinary"), (0, "linked")):
        reference, expected, work = gradients_for("direct", sample, i)
        record = result[name] = dict(direct=work)
        for order in ("ce_only", "tied"):
            values, actual, counts = gradients_for(order, sample, i)
            exact(
                reference, values, "outputs, other gradients and all individual table contributions"
            )
            if order == "tied":
                exact(expected, actual, "tied gradient")
            record[order] = dict(
                counts,
                changed=int((expected != actual).sum()),
                max_abs=float((expected - actual).abs().max()),
            )
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, sort_keys=True), flush=True)
