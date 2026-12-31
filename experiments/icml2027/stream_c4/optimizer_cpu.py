"""Generated two-rank CPU qualification on the real optimizer update path."""

import argparse
from datetime import timedelta
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from confirmation_training.binding import bind
from cycle_four import campaign, replay
from data import sha
from stream_update.adapter import CpuAutocast
from stream_update.state import state
from training import train
from window_gain import digest
from . import MODES, require
from . import distributed, optimizer


class Generated:
    def __init__(self, step):
        self.rows, self.ids, self.mask = distributed.synthetic(step - 1)

    def get(self, j):
        return self.ids[j].numpy(), self.mask[j].numpy()


def reference(net, opt, recipe, step, data, extra):
    # Leave training inputs, control flow and all row scopes unwrapped.
    forward = bind(train.backward, torch=CpuAutocast())
    proof = {}

    def capture(*args, **kwargs):
        stats = forward(*args, **kwargs)
        proof["pre_clip"] = optimizer.gradient_digest(net.module)
        return stats

    for group in opt.param_groups:
        group["lr"] = recipe.lr(step, replay.TOKENS[step])
    result = bind(train.update, backward=capture)(
        net, opt, data, 0, 320, 4, step, torch.device("cpu"), recipe, extra
    )
    return dict(
        **proof,
        loss=optimizer.loss_record(result),
        post=state(net.module, opt, step, True),
    )


def restore(arm, mode, saved=None):
    return distributed.build(
        arm, mode, io.BytesIO(saved) if saved is not None else None
    )


def step_at(net, opt, step, recipe, mode):
    bundle = Generated(step)
    extra = train.Targets(net.module.cfg, None, None)
    if mode == "original":
        value = reference(net, opt, recipe, step, bundle, extra)
        meters = None
    else:
        runner = optimizer.ScopedUpdate(mode, generated=True)
        item = runner.apply(
            net, opt, bundle, 0, 320, 4, step, torch.device("cpu"), recipe, extra
        )
        require(
            item["rows"] == [dist.get_rank(), dist.get_rank() + 2]
            and item["step"] == step,
            "incorrect rank scheduling",
        )
        value = {k: item[k] for k in ("pre_clip", "loss", "post")}
        meters = [
            sum(v[k] for v in item["leases"]) for k in ("casts", "forward", "replay")
        ]
    require(
        value["loss"]["answer_count"] == 11 and value["loss"]["packed"] is None,
        "changed global denominator",
    )
    train.consensus(value)
    return value, meters


def exercise(arm):
    recipe = campaign.Recipe(**campaign.design(arm, 120))
    matches = {}
    first = None
    expected = None
    for mode in ("original", *MODES):
        cls = "native" if mode == "original" else mode
        net, opt = restore(arm, cls)
        start = state(net.module, opt, 0, False)
        if first is None:
            first = start
        require(start == first, "different initialization")
        a, row1 = step_at(net, opt, 1, recipe, mode)
        raw = io.BytesIO()
        torch.save((net.module.state_dict(), opt.state_dict()), raw)
        b, row2 = step_at(net, opt, 2, recipe, mode)
        del net, opt
        net, opt = restore(arm, cls, raw.getvalue())
        require(
            state(net.module, opt, 1, False) == dict(a["post"], gradients=None),
            "restore mismatch",
        )
        again, row3 = step_at(net, opt, 2, recipe, mode)
        require(
            again == b and row2 == row3, "restart changed the second optimizer update"
        )
        del net, opt
        if expected is None:
            expected = [a, b]
        require(expected == [a, b], "full update differs from unwrapped reference")
        whole = train.gather([row1, row2])
        if mode != "original":
            totals = [sum(v[i] for rank in whole for v in rank) for i in range(3)]
            require(
                totals[0] == (8 if mode in ("cast", "both") else 0),
                "cast lifespan mismatch",
            )
            matches[mode] = dict(
                casts=totals[0], forwards=totals[1], replays=totals[2], matched=True
            )
    return dict(
        initialization=digest(first),
        reference=digest(expected),
        gradient_norms=[x["loss"]["grad"] for x in expected],
        objectives=[x["loss"]["objective"] for x in expected],
        methods=matches,
        restart_verified=True,
    )


def participant(rank, root, arms):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=300),
    )
    try:
        results = {}
        for arm in arms:
            results[arm] = exercise(arm)
            if rank == 0:
                print("verified", arm, flush=True)
        train.consensus(results)
        if rank == 0:
            (root / "evidence.json").write_text(
                json.dumps(results, sort_keys=True, allow_nan=False)
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def experiment(arms):
    require(
        tuple(arms) in (campaign.ROSTER, ("F2",)), "expected F2 smoke or all four arms"
    )
    with TemporaryDirectory(prefix="cycle-four-cpu-") as folder:
        root = Path(folder)
        mp.spawn(participant, args=(root, arms), nprocs=2, join=True)
        measurements = json.loads((root / "evidence.json").read_text())
    sources = (
        __file__,
        optimizer.__file__,
        distributed.__file__,
        train.__file__,
        train.inputs.__code__.co_filename,
        optimizer.state.__code__.co_filename,
        optimizer.row_scope.__code__.co_filename,
        optimizer.CpuAutocast.autocast.__code__.co_filename,
        optimizer.model.__file__,
        Path(__file__).with_name("OPTIMIZER.md"),
    )
    return dict(
        version="paired-cycle-four-updates-cpu-v1",
        split="generated",
        torch=str(torch.__version__),
        seed=42,
        ranks=2,
        backend="gloo",
        precision="cpu-bf16",
        fused=False,
        batch=4,
        width=320,
        stream_policy=[4096, 16],
        ce_chunk=13,
        answer_tokens=11,
        ordinary_tokens=960,
        source=digest([sha(Path(n)) for n in sources]),
        distinct_steps=2,
        invocations_per_rank=len(arms) * 5 * 3,
        results=measurements,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    require(
        not args.out.exists() and not args.out.is_symlink(), "use a new receipt file"
    )
    report = experiment(("F2",) if args.smoke else campaign.ROSTER)
    with args.out.open("x") as stream:
        print(
            json.dumps(report, allow_nan=False, sort_keys=True, indent=2), file=stream
        )
