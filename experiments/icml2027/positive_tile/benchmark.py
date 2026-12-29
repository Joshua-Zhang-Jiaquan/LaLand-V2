"""Paired synthetic CPU forward and first-derivative benchmark. No checkpoint or tokenizer."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
from time import process_time_ns
import weakref

import torch

from positive_online import stream
from .accounting import trace, ROUTES, measure
from .reader import TiledPrefix

MODES = ("native", "online", "batch", "factor")
REPEATS = 8


def check(ok, why):
    if not ok:
        raise ValueError(why)


def cuts(pages, cut, route):
    for j, q in enumerate(trace(pages, cut, route)):
        starts = torch.tensor([p for p, _ in q], dtype=torch.long)
        choices = torch.tensor(
            [[list(ids[1:]) + [-1] * (2 - len(ids[1:])) for _, ids in q]], dtype=torch.long
        )
        yield j * cut, (j + 1) * cut, starts, choices


def read(data, parts, mode, chunk, tile, record=None):
    if mode in MODES[:2]:
        return stream.readout(data, parts, chunk, native=mode == "native")
    prefix = TiledPrefix(chunk=chunk, tile=tile, mode=mode)
    results = []
    for start, end, pos, choices in parts:
        k, v, *gates = [t[:, start:end] for t in data]
        f, w = gates or (None, None)
        prefix = prefix.append(k, v, forget=f, write=w)
        bank = prefix.partition(pos, choices)
        results.append(bank[:5])
        if record is not None:
            record.update(bank.work)
    return tuple(torch.cat(rows, dim=1) for rows in zip(*results, strict=True))


def forward_storage(data, parts, mode, chunk, tile):
    # The weak references expire as temporary graphs disappear. Avoid real storage
    # copies and count a whole storage once even when many views reference it.
    alive = weakref.WeakValueDictionary()
    count = 0

    def pack(tensor):
        nonlocal count
        count += 1
        value = tensor.detach()
        alive[count] = value
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        record = Counter()
        out = read(data, parts, mode, chunk, tile, record=record)
    retained = {
        x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in list(alive.values())
    }
    for x in (*data, *out):
        retained.pop(x.untyped_storage().data_ptr(), None)
    return (
        dict(non_io_saved_storage_bytes=sum(retained.values()), live_saved_views=len(alive)),
        record,
    )


def step(data, parts, probe, mode, chunk, tile):
    start = process_time_ns()
    result = read(data, parts, mode, chunk, tile)
    loss = (probe * result[0]).mean() + result[1].square().mean() + result[2].square().mean()
    pre = process_time_ns()
    grads = torch.autograd.grad(loss, data)
    stop = process_time_ns()
    elapsed = ((pre - start) / 1e6, (stop - pre) / 1e6, (stop - start) / 1e6)
    return elapsed, tuple(t.detach() for t in result), grads


def compare(pages, cut, route, gated, *, dim=64, chunk=16, tile=32, repeats=REPEATS):
    check(
        type(repeats) is int and repeats >= 4 and repeats % 4 == 0, "use complete Latin rotations"
    )
    data = stream.sample(pages, dim, gated)
    parts = list(cuts(pages, cut, route))
    probe = torch.randn(
        (1, pages // 2, 1, 2 * dim, dim + 1), generator=torch.Generator().manual_seed(623)
    )

    def run(mode):
        return step(data, parts, probe, mode, chunk, tile)

    _, reference, ref_grads = run("online")
    checks = {}
    for mode in MODES:
        _, result, grads = run(mode)
        check(
            all(torch.isfinite(x).all() for x in (*result, *grads)), "nonfinite output or gradient"
        )
        check(
            all(torch.equal(a, b) for a, b in zip(result[1:], reference[1:], strict=True)),
            "exact lanes or token count",
        )
        diff = stream.relative(result[0], reference[0])
        err = max(stream.relative(a, b) for a, b in zip(grads, ref_grads, strict=True))
        if mode in ("batch", "factor"):
            check(max(diff, err) <= 3e-5, "candidate diverged on a generated case")
            check((result[0][..., -1] >= 0).all(), "negative mass")
        storage, record = forward_storage(data, parts, mode, chunk, tile)
        if mode in ("batch", "factor"):
            workload = measure(pages, chunk, cut, route, mode=mode, tile=tile)
            for field in (
                "queries",
                "contracted_local_pages",
                "visible_local_pages",
                "direct_pages",
                "projected_pages",
                "factored_terms",
                "groups",
            ):
                check(workload[field] == record[field], "work mismatch " + field)
            check(
                workload["distinct_requests"] == record["unique_locals"]
                and workload["local_visits"] == record["partials"],
                "request inventory",
            )
        checks[mode] = dict(state_l2=diff, gradient_max_l2=err, **storage)
    del reference, ref_grads, result, grads
    elapsed = {k: [] for k in MODES}
    for i in range(repeats):
        j = i % 4
        for name in (*MODES[j:], *MODES[:j]):
            elapsed[name].append(run(name)[0])
    totals = {}
    for name, rows in elapsed.items():
        forward, backward, total = map(median, zip(*rows, strict=True))
        totals[name] = total
        checks[name].update(
            forward_ms=forward,
            backward_ms=backward,
            total_ms=total,
            total_samples_ms=[z[-1] for z in rows],
        )
    return dict(
        pages=pages,
        dim=dim,
        cut=cut,
        route=route,
        gated=gated,
        chunk=chunk,
        tile=tile,
        checks=checks,
        batch_over_online=totals["batch"] / totals["online"],
        factor_over_online=totals["factor"] / totals["online"],
        factor_over_native=totals["factor"] / totals["native"],
    )


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized(),
        "use single-thread CPU only",
    )
    check(
        args.out.is_absolute() and not args.out.exists() and not args.out.is_symlink(),
        "fresh path required",
    )
    cases = []
    for pages in (64, 256):
        for cut in (8, 64):
            for gated in (False, True):
                for kind in ROUTES:
                    cases.append(compare(pages, cut, kind, gated))
                    print("measured", len(cases), pages, cut, gated, kind, flush=True)
    report = dict(
        synthetic=True,
        hardware_qualified=False,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        clock="CPU process time",
        repeats=REPEATS,
        cases=cases,
    )
    with args.out.open("x") as fh:
        json.dump(report, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")


if __name__ == "__main__":
    main()
