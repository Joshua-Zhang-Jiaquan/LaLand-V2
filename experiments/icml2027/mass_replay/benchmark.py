"""CPU bank comparison with a delayed first failure and a frequent-failure stress panel."""

import argparse
import json
import os
from pathlib import Path

import torch
from confirmation_training.binding import bind
from positive_online import stream
from positive_tile import benchmark as ref

from .cases import CONTRAST, MODES, ORDERS, grid
from .reader import Adaptive


def read(data, parts, mode, chunk, tile, record=None):
    if mode in ("native", "batch"):
        return ref.read(data, parts, mode, chunk, tile, record)
    if mode != "adaptive" or (chunk, tile) != (16, 32):
        raise ValueError("invalid treatment")
    reader = Adaptive()
    rows = []
    for start, stop, _, ids in parts:
        k, v, *gates = [x[:, start:stop] for x in data]
        f, w = gates or (None, None)
        rows.append(reader.step(k, v, ids, forget=f, write=w))
    if record is not None:
        record.update(reader.work)
        record["calls"] = reader.calls
        record["repairs"] = reader.repairs
    return tuple(torch.cat(r, 1) for r in zip(*rows, strict=True))


# Retain exactly the measured loss, storage scope, first backward and timing boundaries.
step = bind(ref.step, read=read)
storage = bind(ref.forward_storage, read=read)


def workload(pages, cut, gated, route):
    raw = stream.sample(pages, 64, gated)
    if route not in CONTRAST:
        return raw, list(ref.cuts(pages, cut, route))
    # Make the head sensitive to removal for the chosen query subset only. A single
    # promoted page carries a much stronger write. Otherwise read only the latest.
    k, v, f, w = raw
    with torch.no_grad():
        f.fill_(1 - 2**-10)
        w.fill_(2**-13)
        w[:, 0].fill_(1)
    parts = []
    for start in range(0, pages, cut):
        pos = torch.arange(start, start + cut, 2)
        ids = torch.full((1, len(pos), 2), -1)
        include = pos == pages - 2 if route == "delayed" else pos >= 4
        ids[0, include, 0] = 0
        parts.append((start, start + cut, pos, ids))
    return raw, parts


def compare(pages, cut, gated, route):
    raw, parts = workload(pages, cut, gated, route)
    probe = torch.randn((1, pages // 2, 1, 128, 65), generator=torch.Generator().manual_seed(623))

    def run(name):
        return step(raw, parts, probe, name, 16, 32)

    # One extra positive call supplies the reference. Each mode also has one
    # untimed complete update and an untimed storage observation before rotation.
    _, truth, derivative = run("batch")
    report = {}
    for mode in MODES:
        _, out, grad = run(mode)
        ref.check(all(torch.isfinite(t).all() for t in (*out, *grad)), "nonfinite trial")
        ref.check(
            all(torch.equal(a, b) for a, b in zip(out[1:], truth[1:], strict=True)),
            "changed exact lanes",
        )
        delta = stream.relative(out[0], truth[0])
        err = max(stream.relative(a, b) for a, b in zip(grad, derivative, strict=True))
        if mode != "native" or route not in CONTRAST:
            ref.check(max(delta, err) < 2e-4, "changed background or derivative")
        extra, counters = storage(raw, parts, mode, 16, 32)
        report[mode] = dict(state_l2=delta, gradient_max_l2=err, **extra, ms=[])
        if mode == "adaptive":
            work = {
                k: counters[k]
                for k in (
                    "calls",
                    "cuts",
                    "empty",
                    "repair_cuts",
                    "repairs",
                    "summary_input_pages",
                    "max_catchup_pages",
                    "queries",
                    "tiles",
                    "direct_pages",
                )
            }
    del truth, derivative, out, grad
    ref.check(work["calls"] == pages // 2 and work["queries"] == work["repairs"], "missing queries")
    if route in CONTRAST:
        expected = 1 if route == "delayed" else pages // 2 - 2
        ref.check(
            work["repairs"] == expected and work["summary_input_pages"] == pages,
            "contrast not triggered",
        )
    for sequence in ORDERS:
        for mode in sequence:
            report[mode]["ms"].append(list(run(mode)[0]))
    return dict(pages=pages, cut=cut, gated=gated, route=route, work=work, checks=report)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ref.check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized(),
        "use single-thread CPU",
    )
    ref.check(
        args.out.is_absolute() and not args.out.exists() and not args.out.is_symlink(),
        "fresh absolute output required",
    )
    results = []
    for case in grid():
        results.append(compare(*case))
        print("measured", len(results), *case, flush=True)
    packet = dict(
        synthetic=True,
        hardware_qualified=False,
        device="cpu",
        threads=1,
        torch=str(torch.__version__),
        clock="CPU process time",
        orders=ORDERS,
        cases=results,
    )
    with args.out.open("x") as out:
        json.dump(packet, out, allow_nan=False, sort_keys=True, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
