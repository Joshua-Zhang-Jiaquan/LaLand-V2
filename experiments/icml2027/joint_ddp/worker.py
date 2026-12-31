"""Local two-rank paired test. No task controller, dataset or accelerator."""

from dataclasses import replace
from datetime import timedelta
import json, os, sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import distributed as dist

import stream_c4
from confirmation_training.binding import bind
from cycle_four import campaign, model
from cycle_two.replay import fixed_ddp
from outer_ddp import worker as fixture
from target_offsets import _Row
from stream_joint import inputs
from stream_joint.model import make
from training import train
from window_gain import digest

from . import MODES, check, source, ARMS


class Rows(fixture.Generated):
    """Match the stored boolean training mask even though the fixture starts with longs."""

    def get(self, index):
        ids, mask = super().get(index)
        return ids, mask.astype(bool)


class Checked(_Row):
    """Delegate the fixture's denominator check and verify its slices on CPU."""

    __slots__ = ()

    def sum(self):
        return self.weight.sum()

    def __getitem__(self, key):
        s = super().__getitem__(key)
        oracle = self.weight[key].reshape(-1).nonzero().flatten()
        check(torch.equal(s.index, oracle), "changed target order")
        return s


def trial(arm, mode, joint):
    cfg = campaign.Recipe(**campaign.design(arm))
    calls = dict(plans=0, layouts=0)

    def indexed(*args):
        xs, linked, seeds = inputs(*args)
        row = xs[-1]
        check(
            type(row) is _Row and row.weight.device.type == "cpu" and row.segment == 64,
            "index path bypass",
        )
        calls["plans"] += 1
        plan = Checked(row.weight, row.segment, row.bounds, row.index, row.versions)
        return (*xs[:-1], plan), linked, seeds

    def build(request, treatment, saved=None):
        check(request == mode and treatment == "original", "outer grouping")
        torch.default_generator.manual_seed(42)
        net = (make if joint else stream_c4.make)(arm, mode, ce_chunk=13)
        check(
            net.cfg == replace(model.preset(arm, "tiny"), ce_chunk=13), "wrong recipe"
        )
        if joint:
            original = net._layout

            def count(*args):
                calls["layouts"] += 1
                return original(*args)

            net._layout = count
        opt = train.optimizer(net.train(), False)
        if saved is not None:
            weights, groups = torch.load(saved, map_location="cpu", weights_only=True)
            net.load_state_dict(weights, strict=True)
            opt.load_state_dict(groups)
        return (
            fixed_ddp(
                net,
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
                bucket_cap_mb=64,
            ),
            opt,
        )

    override = SimpleNamespace(**dict(vars(train), inputs=indexed)) if joint else train
    update = bind(fixture.update, Generated=Rows, train=override)
    exercise = bind(fixture.exercise, update=update, build=build)
    state, results = exercise(mode, "original", cfg)
    if joint:
        check(
            calls["layouts"] >= 2 * (4 + 5 + 5) and calls["plans"] == 6,
            "incomplete joint execution",
        )
    else:
        check(calls == dict(plans=0, layouts=0), "control contamination")
    return state, results, train.gather(calls)


def rehearse(arm):
    check(
        arm in ARMS and dist.get_world_size() == 2 and dist.get_backend() == "gloo",
        "rank context",
    )
    modes = {}
    for mode in MODES:
        left = trial(arm, mode, False)
        right = trial(arm, mode, True)
        check(
            left[:2] == right[:2], "different outputs, gradients, optimizer or replay"
        )
        modes[mode] = dict(
            start=digest(left[0]),
            updates=[digest(item) for item in left[1]],
            calls=right[2],
        )
    return dict(
        source=source(),
        arm=arm,
        modes=modes,
        torch=str(torch.__version__),
        world=2,
        backend="gloo",
    )


def main():
    path = Path(sys.argv[1]).resolve(strict=True)
    rank = int(sys.argv[2])
    arm = sys.argv[3]
    check(
        path.parent == Path(__file__).resolve().parent
        and rank in (0, 1)
        and arm in ARMS
        and os.environ.get("GLOO_SOCKET_IFNAME") == "lo"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "local launcher only",
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(path / "store").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=240),
    )
    try:
        report = train.consensus(rehearse(arm))
        if not rank:
            (path / "result.json").write_text(
                json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
