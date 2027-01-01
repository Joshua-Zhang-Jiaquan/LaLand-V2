"""Eight CPU ranks compare an auxiliary signal against a serial dense oracle.

Only generated, low-dimensional tensors. No data, checkpoints, cluster or production imports.
"""

import argparse
import copy
import gc
from datetime import timedelta
from itertools import permutations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from .loss import distributed_loss
from .scores import corrected_scores

CHOSEN = (0, 3, 5, 7)
WORLD = 8
SLOTS = 32
V = 16
WEIGHT = 0.05 / 4
TOL = 1e-11


def data(step, owners):
    g = torch.Generator().manual_seed(42 + step)
    x = torch.randn(16, 6, generator=g, dtype=torch.float64)
    ids = torch.randint(8, 16, (16, SLOTS), generator=g)
    labels = torch.randint(16, (16,), generator=g)
    for j, r in enumerate(owners):
        labels[8 + r] = CHOSEN[j]
        if step == 0 and j < 2:
            ids[8 + r, :3] = torch.tensor([0, 0, 7])
        if step == 1:
            x[8 + r] = x[8 + owners[0]].clone()
    return x, ids, labels


def pieces(output):
    return output[..., :V], output[..., V : V + SLOTS], output[..., -1]


def reference(net, x, ids, labels, owners):
    v, p, g = pieces(net(x))
    copy = torch.zeros_like(v).scatter_add(1, ids, p.softmax(-1))
    prob = (-g).sigmoid()[:, None] * v.softmax(-1) + g.sigmoid()[:, None] * copy
    nll = -prob[range(16), labels].log()
    active = [8 + r for r in owners]
    plain = [j for j in range(16) if j not in active]
    main = 0.95 * nll[plain].mean() + 0.05 * nll[active].mean()
    matrix = prob[active][:, list(CHOSEN)].log()
    scores = torch.stack(
        [matrix[range(4), list(s)].sum() for s in permutations(range(4))]
    )
    return main, scores.logsumexp(0) - matrix.diagonal().sum()


def partial(net, x, ids, labels, j, owners):
    v, p, g = pieces(net(x[j]))
    y = labels[j]
    base = F.cross_entropy(v[None, :], y[None])
    ptr = p.log_softmax(0)
    keep, copy = F.logsigmoid(-g), F.logsigmoid(g)
    match = ids[j] == y
    nll = base - keep
    if match.any():
        nll = -torch.logaddexp(keep - base, copy + ptr[match].logsumexp(0))
    if j < 8 or j - 8 not in owners:
        return WORLD * 0.95 / 12 * nll, v[:4] * 0
    vals = corrected_scores(
        v,
        base,
        torch.tensor(CHOSEN),
        owners.index(j - 8),
        ids=ids[j],
        valid=torch.ones_like(ids[j], dtype=torch.bool),
        pointer=ptr,
        log_keep=keep,
        log_copy=copy,
    )
    return WORLD * 0.05 / 4 * nll, vals


def run(rank, url, dest):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=WORLD,
        init_method=url,
        timeout=timedelta(seconds=90),
    )
    try:
        net = DistributedDataParallel(nn.Linear(6, V + SLOTS + 1, dtype=torch.float64))
        ref = copy.deepcopy(net.module)
        opts = [
            torch.optim.AdamW(
                m.parameters(), lr=0.0003, betas=(0.9, 0.95), foreach=False
            )
            for m in (net, ref)
        ]
        rows = []
        for step, owners in enumerate(((5, 1, 6, 0), (3, 7, 4, 2))):
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            data_args = data(step, owners)
            main, aux = reference(ref, *data_args, owners)
            aux_grad = torch.autograd.grad(
                aux, tuple(ref.parameters()), retain_graph=True
            )
            norm = max(t.abs().max().item() for t in aux_grad)
            if (step == 0 and norm < 1e-6) or (step == 1 and norm > TOL):
                raise AssertionError("missing or spurious edit response")
            (main + WEIGHT * aux).backward()
            with net.no_sync():
                z, _ = partial(net, *data_args, rank, owners)
                z.backward()
            u, row = partial(net, *data_args, rank + 8, owners)
            buffer = [torch.empty_like(row) for _ in range(WORLD)]
            dist.all_gather(buffer, row.detach().contiguous())
            extra, report = distributed_loss(torch.stack(buffer), owners, rank, row)
            (u + WEIGHT * extra).backward()
            original = (z.detach() + u.detach()) / WORLD
            dist.all_reduce(original)

            def err(is_grad):
                return max(
                    (
                        (p.grad - q.grad if is_grad else p - q)
                        .detach()
                        .abs()
                        .max()
                        .item()
                    )
                    for p, q in zip(net.parameters(), ref.parameters(), strict=True)
                )

            metrics = [
                (original - main.detach()).abs().item(),
                (report - aux.detach()).abs().item(),
                err(True),
            ]
            for opt in opts:
                opt.step()
            metrics.append(err(False))
            out = torch.tensor(metrics, dtype=torch.float64)
            dist.all_reduce(out, op=dist.ReduceOp.MAX)
            if not torch.isfinite(out).all() or out.max() > TOL:
                raise AssertionError("oracle mismatch")
            rows.append(
                dict(
                    control="same input" if step else "different inputs",
                    owners=owners,
                    assignment=report.item(),
                    max_oracle_aux_grad=norm,
                    max_errors=dict(
                        zip(
                            ("ce", "assignment", "gradient", "parameters"),
                            out.tolist(),
                            strict=True,
                        )
                    ),
                )
            )
        if rank == 0:
            result = dict(
                version=1,
                training=False,
                world=8,
                backend="gloo",
                seed=42,
                torch=str(torch.__version__),
                dtype="float64",
                absolute_tolerance=TOL,
                coefficient=WEIGHT,
                steps=rows,
            )
            with Path(dest).open("x") as f:
                f.write(
                    json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    dest = parser.parse_args().output.absolute()
    if (
        os.getenv("CUDA_VISIBLE_DEVICES") != ""
        or os.getenv("GLOO_SOCKET_IFNAME") != "lo"
        or dest.exists()
    ):
        raise ValueError(
            "requires hidden accelerators, local loopback and fresh output"
        )
    torch.set_num_threads(1)
    # Load optimizer imports before forking the single-threaded CPU reference.
    torch.optim.AdamW(nn.Linear(1, 1).parameters(), foreach=False)
    with TemporaryDirectory() as tmp:
        # Leave the read-only import graph in shared pages across CPU ranks.
        gc.collect()
        gc.freeze()
        mp.start_processes(
            run,
            args=((Path(tmp) / "rendezvous").as_uri(), dest),
            nprocs=WORLD,
            join=True,
            start_method="fork",
        )
