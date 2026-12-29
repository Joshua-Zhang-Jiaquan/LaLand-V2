"""Measure the registered 32 CPU workloads with and without a value check."""

from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path

import torch
from confirmation_training.binding import bind
from mass_replay import benchmark as base
from mass_replay.cases import grid
from positive_online import stream
from positive_tile import benchmark as ref

from .reader import Guarded
from .stress import DESIGN, environment, require

MODES = ("adaptive", "guarded", "batch")
ORDERS = tuple(permutations(MODES))
FIELDS = (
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

guarded = bind(base.read, Adaptive=Guarded)


def read(data, parts, mode, chunk, tile, record=None):
    if mode == "guarded":
        return guarded(data, parts, "adaptive", chunk, tile, record)
    require(mode in MODES, "unknown treatment")
    return base.read(data, parts, mode, chunk, tile, record)


step = bind(ref.step, read=read)
storage = bind(ref.forward_storage, read=read)


def compare(pages, cut, gated, route):
    data, parts = base.workload(pages, cut, gated, route)
    probe = torch.randn((1, pages // 2, 1, 128, 65), generator=torch.Generator().manual_seed(623))

    def run(mode):
        return step(data, parts, probe, mode, 16, 32)

    _, truth, derivative = run("batch")
    report, work = {}, {}
    for mode in MODES:
        _, out, grad = run(mode)
        require(all(torch.isfinite(t).all() for t in (*out, *grad)), "nonfinite trial")
        require(
            all(torch.equal(a, b) for a, b in zip(out[1:], truth[1:], strict=True)),
            "changed exact lanes",
        )
        delta = stream.relative(out[0], truth[0])
        err = max(stream.relative(a, b) for a, b in zip(grad, derivative, strict=True))
        extra, counters = storage(data, parts, mode, 16, 32)
        report[mode] = dict(state_l2=delta, gradient_max_l2=err, **extra, ms=[])
        if mode != "batch":
            work[mode] = {k: counters[k] for k in FIELDS}
            require(
                counters["calls"] == pages // 2 and counters["queries"] == counters["repairs"],
                "missing query",
            )
    del truth, derivative, out, grad
    for sequence in ORDERS:
        for mode in sequence:
            report[mode]["ms"].append(list(run(mode)[0]))
    return dict(pages=pages, cut=cut, gated=gated, route=route, work=work, checks=report)


def main():
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    environment()
    require(
        dest.is_absolute() and not dest.exists() and not dest.is_symlink(),
        "fresh absolute output required",
    )
    rows = []
    for case in grid():
        rows.append(compare(*case))
        print("measured", len(rows), *case, flush=True)
    packet = dict(
        synthetic=True,
        hardware_qualified=False,
        device="cpu",
        design=DESIGN,
        threads=1,
        torch=str(torch.__version__),
        clock="CPU process time",
        orders=ORDERS,
        cases=rows,
    )
    with dest.open("x") as out:
        json.dump(packet, out, allow_nan=False, sort_keys=True, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
