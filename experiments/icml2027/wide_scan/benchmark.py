"""CPU-only synthetic comparison, including one loss and its first backward."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import process_time_ns
import weakref

import torch

from positive_online import stream
from positive_tile import benchmark as previous

from .reader import readout
from .checks import ARMS, REPEATS, cohort, inspect, rotation


def require_cpu():
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or torch.cuda.is_initialized()
        or torch.get_num_threads() != 1
        or not torch.is_grad_enabled()
        or not __debug__
    ):
        raise ValueError("run on single-thread CPU with assertions and autograd enabled")


def run(arm, data, cuts):
    if arm in ("native", "batch"):
        return previous.read(data, cuts, arm, 16, 32)
    if arm not in ("state", "pages"):
        raise ValueError("unknown precision experiment")
    return readout(data, cuts, exact=arm == "pages")


def retained(arm, data, cuts):
    """Count non-input, non-output storage still saved at the end of forward."""
    saved = weakref.WeakValueDictionary()
    total = 0

    def remember(x):
        nonlocal total
        total += 1
        value = x.detach()
        saved[total] = value
        return value

    def storage(tensor):
        return tensor.untyped_storage()

    with torch.autograd.graph.saved_tensors_hooks(remember, lambda x: x):
        result = run(arm, data, cuts)
    active = list(saved.values())
    sizes = {storage(t).data_ptr(): storage(t).nbytes() for t in active}
    for t in (*data, *result):
        sizes.pop(storage(t).data_ptr(), None)
    return dict(live_views=len(active), retained_bytes=sum(sizes.values()))


def step(arm, data, cuts, probe):
    start = process_time_ns()
    result = run(arm, data, cuts)
    loss = (probe * result[0]).mean() + result[1].square().mean() + result[2].square().mean()
    boundary = process_time_ns()
    gradients = torch.autograd.grad(loss, data)
    stop = process_time_ns()
    return (boundary - start, stop - boundary), tuple(t.detach() for t in result), gradients


def check(arm, data, cuts, probe, reference, derivatives):
    _, result, gradients = step(arm, data, cuts, probe)
    if not all(torch.equal(a, b) for a, b in zip(result[1:], reference[1:], strict=True)):
        raise ValueError("exact K/V, validity or background count changed")
    if not all(torch.isfinite(x).all() for x in (*result, *gradients)):
        raise ValueError("nonfinite outputs or gradients")
    positive = result[-1] > 0
    mass = result[0][..., -1]
    error = stream.relative(result[0], reference[0])
    grads = [stream.relative(x, y) for x, y in zip(gradients, derivatives, strict=True)]
    return dict(
        state_l2=error,
        gradient_l2=grads,
        nonpositive_when_present=int((mass[positive] <= 0).sum()),
        nonzero_when_empty=int(result[0][~positive].count_nonzero()),
        **retained(arm, data, cuts),
    )


def compare(pages, cut, gated, route, *, dim=64):
    require_cpu()
    cuts = list(previous.cuts(pages, cut, route))
    data = stream.sample(pages, dim, gated)
    probe = torch.randn(
        (1, pages // 2, 1, 2 * dim, dim + 1), generator=torch.Generator().manual_seed(623)
    )
    _, reference, derivatives = step("batch", data, cuts, probe)
    checks = {m: check(m, data, cuts, probe, reference, derivatives) for m in ARMS}
    del reference, derivatives
    records = {m: [] for m in ARMS}
    for j in range(REPEATS):
        for m in rotation(j):
            records[m].append(step(m, data, cuts, probe)[0])
    for m, pairs in records.items():
        checks[m].update(pairs_ns=pairs, median_ns=median(f + b for f, b in pairs))
    return dict(pages=pages, cut=cut, gated=gated, route=route, dim=dim, arms=checks)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require_cpu()
    if not args.out.is_absolute() or args.out.exists() or args.out.is_symlink():
        raise ValueError("fresh path required")
    rows = []
    for params in cohort():
        rows.append(compare(*params))
        print("measured", len(rows), *params, flush=True)
    record = dict(
        clock="process_time_ns",
        device="cpu",
        torch=str(torch.__version__),
        synthetic=True,
        hardware_qualified=False,
        threads=1,
        chunk=16,
        tile=32,
        order=[list(rotation(i)) for i in range(REPEATS)],
        cases=rows,
    )
    report = inspect(record)
    payload = json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n"
    with args.out.open("x") as out:
        out.write(payload)
    print(report)


if __name__ == "__main__":
    main()
