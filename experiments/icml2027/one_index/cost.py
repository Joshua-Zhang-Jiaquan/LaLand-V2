"""Synthetic selector-only paired timing. No weights, development panel or data source."""

import argparse
import json
from statistics import median
import time

import torch

from architecture import lexical
from architecture.archive import Pages
from data import check

from .lookup import lookup


def timed(device, fn):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - start, result


def measure(call, device, repeats):
    check(repeats % 2 == 0 and repeats >= 4, "even paired repeats")
    baseline = [None, None]
    times = [[], []]
    for k in range(-2, repeats):
        for i in (0, 1) if k % 2 == 0 else (1, 0):
            dt, (rank, index) = timed(device, lambda: call[i]())
            # Clean commit has no return shortlist.
            if rank is None:
                rank = index[:, 0:1, :2]
            if baseline[i] is None:
                baseline[i] = rank[..., :2].clone()
            check(torch.equal(rank[..., :2], baseline[i]), "unstable rank")
            del rank, index
            if k >= 0:
                times[i].append(round(dt * 1e6, 2))
    return dict(
        unit="us",
        lexical=times[0],
        conditional=times[1],
        median_ratio=median(times[1]) / median(times[0]),
        different_pairs=int((baseline[0] != baseline[1]).any(-1).sum()),
    )


@torch.inference_mode()
def paired(device, repeats, batch):
    g = torch.Generator().manual_seed(42)
    x = torch.randint(248000, (batch, 1024, 16), dtype=torch.int32, generator=g)
    # Heavy repetition together with one unambiguous two-hop query per row.
    x[:, :960] %= 512
    x[:, 6] = torch.arange(5000, 5016)
    x[:, 700, :8] = x[:, 6, 8:]
    x[:, -3, -8:] = x[:, 6, :8]
    x = x.to(device)
    ids = Pages((x,))
    pos = torch.arange(0, x.size(1), 2, device=device)
    routes = (lexical.lookup, lookup)
    writes = [lambda f=f: f(x, pos, 0, None, ids, batch, skip=True) for f in routes]
    full = [lambda f=f: f(x, pos, 0, None, ids, batch) for f in routes]
    prefix = x[:, :-2]
    archive = Pages((prefix,))
    _, prior = lexical.lookup(prefix, pos[:-1], 0, None, archive, batch, skip=True)
    reads = [lambda f=f: f(None, pos[-1:], 1022, prior, archive, batch) for f in routes]
    first, c1 = full[0]()
    second, c2 = full[1]()
    check(torch.equal(c1, c2), "index write mismatch")
    check(
        torch.equal(second[:, -1, :2], x.new_tensor([6, 700]).expand(batch, 2)),
        "missing chain",
    )
    del c1, c2
    for call, ref in zip(reads, (first, second), strict=True):
        rank, carry = call()
        check(
            carry is prior and torch.equal(rank[:, 0, :2], ref[:, -1, :2]),
            "last query mismatch",
        )
    return dict(
        batch=batch,
        logical_posting_slots=62,
        index_bytes_per_row=prior[0].numel() * 4,
        packed_lookup_16384=measure(full, device, repeats),
        clean_write_16384=measure(writes, device, repeats),
        query_16352=measure(reads, device, repeats),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--repeats", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device(a.device)
    result = dict(
        device=a.device,
        torch=str(torch.__version__),
        seed=42,
        threads=1,
        results=[paired(device, a.repeats, b) for b in (1, 8)],
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
