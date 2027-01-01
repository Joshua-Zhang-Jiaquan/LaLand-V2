"""Read the real row and its two gradients in the streamed training contexts."""

from contextlib import contextmanager, nullcontext

import torch
from torch import distributed as dist

from generated_step.rows import SEED
from state_device import row_scope
from stream_update.state import fingerprint
from vocab_qualify.protocol import check

from .audit import gradients


class Capture:
    """Keep two detached hidden tensors and two gradient copies through the step.

    Cloning gradients and retaining teacher outputs change memory and timing.
    Inspect the full byte records only after collecting the device counters.
    """

    def __init__(self, data, candidate):
        self.data = data
        self.candidate = candidate
        self.snapshots = []
        self.inputs = []

    @contextmanager
    def row(self, ddp, members, rows, linked, seeds, hidden):
        slot = len(self.inputs)
        index = dist.get_rank() + dist.get_world_size() * slot
        ids, mask, t, weights = rows
        net = ddp.module
        weight = weights.row.weight if self.candidate else weights
        check(
            slot in (0, 1)
            and members == [index]
            and seeds == [SEED + 64 * self.data.step + index]
            and hasattr(net, "_candidate") is self.candidate
            and ddp.require_backward_grad_sync is bool(slot)
            and (
                hidden.dtype == torch.float32
                or (hidden.is_cuda and hidden.dtype == torch.bfloat16)
            )
            and hidden.device == ids.device
            and hidden.shape == (1, self.data.width, net.cfg.d_model)
            and not hidden.requires_grad,
            "changed serial row, seed, teacher shape or no_sync policy",
        )
        values = dict(
            ids=ids, mask=mask, t=t, weight=weight, linked=linked, teacher=hidden
        )
        selection = None
        if self.candidate:
            row = weights.row
            check(
                row.seeds == tuple(seeds)
                and row.arm == "D2"
                and row.segment == (64 if self.data.tiny else 4096)
                and (weight._version, row.index._version) == row.versions
                and all(
                    x is o and x._version == v
                    for x, (o, v) in zip(rows[:3], weights.originals, strict=True)
                ),
                "selection or source was stale",
            )
            selection = row.index, row.index._version, row.bounds, row.segment
        versions = {k: x._version for k, x in values.items()}
        with row_scope(net) if self.candidate else nullcontext():
            yield
        check(
            ddp.require_backward_grad_sync is bool(slot)
            and getattr(net, "_lease", None) is None
            and not getattr(net, "_in_row", False),
            "premature synchronization or escaped lease",
        )
        self.inputs.append((index, seeds[0], values, versions, selection))
        self.snapshots.append(gradients(net, copy=True))

    def verify(self):
        check(
            len(self.inputs) == len(self.snapshots) == 2,
            "two completed serial rows required",
        )
        records = []
        for index, seed, x, versions, selection in self.inputs:
            source, labels = self.data.get(index)
            expected = (
                torch.from_numpy(labels)
                if labels.any()
                else torch.ones(self.data.width, dtype=torch.bool)
            )
            check(
                versions == {k: v._version for k, v in x.items()}
                and torch.equal(x["ids"][0].cpu(), torch.from_numpy(source))
                and torch.equal(x["weight"].flatten().cpu(), expected.float())
                and x["linked"].tolist() == [bool(labels.any())]
                and not x["mask"].any()
                and (x["t"] == 1).all(),
                "input does not match the generated objective",
            )
            if selection is not None:
                idx, version, bounds, segment = selection
                verify_selection(
                    idx, version, bounds, segment, torch.from_numpy(labels)
                )
            records.append(
                dict(index=index, seed=seed, sync=bool(records), inputs=fingerprint(x))
            )
        return records


def verify_selection(idx, version, bounds, segment, labels):
    width = labels.numel()
    check(
        (width, segment) in ((256, 64), (131072, 4096))
        and labels.shape == (width,)
        and labels.dtype == torch.bool
        and not labels.is_cuda,
        "invalid label geometry",
    )
    offsets = torch.nonzero(labels, as_tuple=True)[0]
    if len(offsets):
        want = offsets % segment
        expected = tuple(
            int((offsets < start).sum()) for start in range(0, width + 1, segment)
        )
    else:
        want = torch.arange(segment)
        expected = ()
    check(
        idx.dtype == torch.long
        and idx._version == version
        and type(bounds) is tuple
        and all(type(x) is int for x in bounds)
        and bounds == expected
        and torch.equal(idx.cpu(), want),
        "unexpected active CE indices",
    )
