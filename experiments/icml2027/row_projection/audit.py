"""Count real decoder master conversions in paired generated training rows."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import json

import torch

from confirmation_training.binding import bind
from state_device import Candidate, row_scope
from state_joint import audit
from stream_cast.candidate import require
from stream_cast.replay import exact
from . import PROJECTIONS, reuse
from .traffic import check_model, geometry


class Meter(audit.CounterMode):
    def __init__(self, net):
        super().__init__(net.cfg)
        self.targets = {
            getattr(layer, name).weight.data_ptr(): (i, name)
            for i, layer in enumerate(net.body)
            for name in PROJECTIONS
        }
        self.casts = Counter()
        self.matrix = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if (
            func is torch.ops.aten._to_copy.default
            and kw.get("dtype") == torch.bfloat16
        ):
            x = args[0]
            if x.dtype == torch.float32 and x.data_ptr() in self.targets:
                self.casts[(self.phase, *self.targets[x.data_ptr()])] += 1
        if func in (
            torch.ops.aten.mm.default,
            torch.ops.aten.addmm.default,
            torch.ops.aten.bmm.default,
        ):
            a, b = args[-2:]
            self.matrix[(self.phase, str(func), tuple(a.shape), tuple(b.shape))] += 1
        return super().__torch_dispatch__(func, types, args, kw)


def run(arm):
    """Restore both original configurations at width 288 after a 256-token first update."""
    cfg = audit.settings(arm)
    results = []
    for step in (1, 2):
        sample = audit.fixture(step)
        size = sample[1].size(1)
        req = Candidate(
            arm=arm,
            size="tiny",
            width=size,
            device=torch.device("cpu"),
            mode="cpu_mirror",
        )
        create = bind(audit.machine, make=lambda _arm: req.make())
        if step == 1:
            pairs = [create(arm, True) for _ in range(2)]
        else:
            restore = bind(audit.reference.restore, machine=create)
            pairs = [restore(*pair, arm, True) for pair in pairs]
        exact(*map(audit._registration, pairs), "registration")
        exact(*(net.state_dict() for net, _ in pairs), "restored parameters")
        exact(*(dict(net.named_buffers()) for net, _ in pairs), "restored buffers")
        seen = []

        @contextmanager
        def scope(net):
            with row_scope(net) as c, reuse(net) as values:
                yield c
            seen.append(asdict(values))

        before = sample[1].clone()
        meters = [Meter(net) for net, _ in pairs]
        outputs = []
        for pair, meter, enter in zip(pairs, meters, (row_scope, scope), strict=True):
            row = bind(audit._row, inputs=req.inputs, row_scope=enter)
            execute = bind(audit._step, _row=row)
            outputs.append(execute(pair, True, meter, cfg, sample, step))
        exact(*outputs, "scores, statistics, gradients, clipping, parameters and AdamW")
        exact(sample[1], before, "frozen teacher")
        require(
            meters[0].calls == meters[1].calls and meters[0].matrix == meters[1].matrix,
            "changed matrix or layout work",
        )
        rows = len(sample[0].rows)
        segments = (size + 63) // 64
        require(
            len(seen) == rows and all(v == seen[0] for v in seen), "inconsistent rows"
        )
        spec = geometry(size, tiny=True)
        native_layout = check_model(pairs[0][0].cfg, True)
        require(
            native_layout["elements"] == spec["elements"] == seen[0]["elements"]
            and rows == spec["rows"]
            and sum(meters[0].casts.values()) == spec["baseline_casts"]
            and sum(meters[1].casts.values()) == spec["cache_casts"]
            and rows * seen[0]["backward"] == spec["fp32_derivatives"],
            "observed casts or derivatives disagree with the projection inventory",
        )
        masters = len(meters[0].targets)
        require(
            masters == seen[0]["masters"] == seen[0]["casts"] == 16,
            "expected four projections in each of four layers",
        )
        for phase in ("forward", "backward"):
            for role in meters[0].targets.values():
                require(
                    meters[0].casts[(phase, *role)] == segments * rows
                    and meters[1].casts[(phase, *role)]
                    == (rows if phase == "forward" else 0),
                    "unexpected master conversions",
                )
        for net, _ in pairs:
            require(
                not net._in_row
                and net._lease is None
                and all(
                    "forward" not in vars(getattr(layer, name))
                    for layer in net.body
                    for name in PROJECTIONS
                ),
                "temporary projections survived the step",
            )
        results.append(
            dict(
                width=size,
                rows=rows,
                per_row=seen[0],
                step=step,
                original_casts=sum(meters[0].casts.values()),
                cached_casts=sum(meters[1].casts.values()),
                matrix_calls=sum(meters[0].matrix.values()),
                empty_tiles=pairs[1][0].witness["empty"],
                preclip=float(outputs[0][1]),
                exact=True,
            )
        )
    return results


if __name__ == "__main__":
    require(
        torch.get_num_threads() == 1 and torch.get_default_device().type == "cpu",
        "one CPU thread required",
    )
    data = {arm: run(arm) for arm in audit.model.ARMS}
    print(
        json.dumps(
            dict(version=1, synthetic=True, rows=data, approved=False),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )
