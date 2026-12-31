"""A local two-rank accumulation, restart and gradient-bucket check. No training data."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from architecture import corruption
from cycle_four import campaign
from cycle_two.replay import fixed_ddp
from data import sha
from stream_cast.distributed import WORLD, agree
from stream_cast.replay import adam, exact, gradients
from training.objective import Batch, combine, placements
from training.train import optimizer

from . import make, row_scope, require
from .audit import signature, optimizer_arrays

LENGTH = 320
SEGMENT = 96


def build(arm, mode, state=None):
    torch.manual_seed(42)
    net = make(arm, mode, ce_chunk=13).train()
    opt = optimizer(net, False)
    if state is not None:
        weights, groups = torch.load(state, map_location="cpu", weights_only=True)
        net.load_state_dict(weights, strict=True)
        opt.load_state_dict(groups)
    return (
        fixed_ddp(
            net, broadcast_buffers=False, gradient_as_bucket_view=True, bucket_cap_mb=64
        ),
        opt,
    )


def synthetic(step):
    # Exactly three ordinary rows and one answer row. Move the latter between ranks.
    rows = [{"answers": []} for _ in range(2 * WORLD)]
    rows[3 - step]["answers"] = [(94, 100), (230, 235)]
    g = torch.Generator().manual_seed(42 + step)
    ids = torch.randint(0, 96, (len(rows), LENGTH), generator=g)
    ids[:, 92:100] = ids[:, 16:24]
    mask = torch.zeros_like(ids)
    for idx, row in enumerate(rows):
        for start, stop in row["answers"]:
            mask[idx, start:stop] = 1
    return rows, ids, mask


def micro(ddp, x, a, seed, sync, group, batch, recipe):
    args = corruption(x, a, seed, decoder="ar")
    with nullcontext() if sync else ddp.no_sync():
        with row_scope(ddp.module) as lease:
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                out = ddp(x, *args, segment=SEGMENT, group=group, seeds=[seed])
                loss, chunk = combine(out, a.any(-1), batch, recipe, WORLD)
            loss.backward()
    if lease is not None:
        require(
            lease.casts == lease.backward == 1 and lease.replay > 0, "nonlocal cast"
        )
    require(getattr(ddp.module, "_lease", None) is None, "live row handle")
    return tuple(t.detach().clone() for t in (*out, loss, chunk))


def exercise(rank, arm, group):
    recipe = campaign.Recipe(**campaign.design(arm))
    (base, opt), (trial, test) = (build(arm, mode) for mode in ("native", "both"))
    exact(base.module.state_dict(), trial.module.state_dict(), "initialization")
    require(agree(base.module.state_dict()), "initial values differ across ranks")
    checks = []
    for step in range(2):
        for o in (opt, test):
            o.zero_grad(set_to_none=True)
        rows, ids, mask = synthetic(step)
        batch = Batch.from_rows(rows, LENGTH)
        require(batch.plain == 3 and batch.labels == 11, "wrong denominators")
        portions = placements(rows, rank, WORLD, packed=False)
        require(len(portions) == 2, "expected accumulation")
        for i, (j,) in enumerate(portions):
            sync = i == 1
            args = (
                ids[j : j + 1],
                mask[j : j + 1],
                42 + 64 * (step + 1) + j,
                sync,
                group,
                batch,
                recipe,
            )
            exact(micro(base, *args), micro(trial, *args), "all outputs")
            exact(gradients(base.module), gradients(trial.module), "gradients")
            require(
                agree(gradients(trial.module)) == sync, "synchronization at wrong row"
            )
        gradient = signature(
            {k: t for k, t in gradients(trial.module).items() if t is not None}
        )
        norms = [
            torch.nn.utils.clip_grad_norm_(n.parameters(), 1.0, error_if_nonfinite=True)
            for n in (base, trial)
        ]
        exact(*norms, "gradient norm")
        exact(gradients(base.module), gradients(trial.module), "clipped gradients")
        opt.step()
        test.step()
        exact(base.module.state_dict(), trial.module.state_dict(), "parameters")
        exact(
            adam(base.module, opt, step + 1),
            adam(trial.module, test, step + 1),
            "optimizer",
        )
        adam_state = optimizer_arrays(trial.module, test)
        require(
            agree(trial.module.state_dict()) and agree(adam_state),
            "diverged across workers",
        )
        checks.append(
            dict(
                gradients=gradient,
                parameters=signature(trial.module.state_dict()),
                moments=signature(adam_state),
                norm=float(norms[0]),
            )
        )
        if step == 0:
            # Keep the control continuous. Replace all candidate objects after reload.
            payload = io.BytesIO()
            torch.save((trial.module.state_dict(), test.state_dict()), payload)
            payload.seek(0)
            del trial, test
            trial, test = build(arm, "both", payload)
            exact(
                base.module.state_dict(),
                trial.module.state_dict(),
                "restored parameters",
            )
            exact(
                adam(base.module, opt, 1),
                adam(trial.module, test, 1),
                "restored optimizer",
            )
    return dict(
        arm=arm,
        group=group,
        updates=checks,
        byte_identity=True,
        distinct_first_microbatch=True,
        synchronized_second_microbatch=True,
        trial_restart_after_first=True,
    )


def run(rank, root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group(
        "gloo",
        init_method=(root / "init").as_uri(),
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(minutes=4),
    )
    try:
        results = [
            exercise(rank, arm, group) for arm in campaign.ROSTER for group in (4, 2)
        ]
        (root / f"results-{rank}").write_text(
            json.dumps(results, allow_nan=False, sort_keys=True)
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized()
        and not dist.is_initialized(),
        "CPU only",
    )
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with TemporaryDirectory() as base:
        root = Path(base).resolve()
        mp.start_processes(run, args=(root,), nprocs=WORLD, start_method="spawn")
        results = [(root / f"results-{rank}").read_bytes() for rank in range(WORLD)]
        require(results[0] == results[1], "rank report mismatch")
    source = hashlib.sha256(
        "".join(
            sha(Path(__file__).with_name(name))
            for name in ("__init__.py", "audit.py", "distributed.py")
        ).encode()
    ).hexdigest()
    output = dict(
        scope="tiny-CPU-BF16-Gloo",
        reducer="cycle_two.replay.fixed_ddp",
        world=WORLD,
        rows_per_rank=2,
        length=LENGTH,
        segment=SEGMENT,
        ce_chunk=13,
        seed=42,
        torch=str(torch.__version__),
        source=source,
        hardware_qualified=False,
        studies=json.loads(results[0]),
    )
    with args.out.open("x") as f:
        print(json.dumps(output, allow_nan=False, sort_keys=True, indent=2), file=f)


if __name__ == "__main__":
    main()
