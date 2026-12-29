"""Synthetic lexical routing work only. Excludes model forward and gradient execution."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from time import process_time_ns
from types import SimpleNamespace

import torch

from architecture import archive, lexical
from . import cost
from .plan import require, shortlists
from .runtime import _Row


VOCAB = 248070


def fixture(n, shape):
    require(shape in cost.SHAPES, "unregistered fixture")
    rand = torch.Generator().manual_seed(20261229)
    ids = torch.randint(0, VOCAB, (1, n), generator=rand)
    if shape == "repeated":
        ids.remainder_(8)
    else:
        # Force both high-entropy and repeated features at the full vocabulary size.
        ids[:, ::9] = 1
        ids[:, 1::9] = 2
        ids[:, 3::17] = 31
    ids[:, 2::257] = VOCAB - 1
    return ids


@dataclass
class Cut:
    new: torch.Tensor
    pos: torch.Tensor
    offset: int
    ids: archive.Pages

    def apply(self, reader, state):
        return reader.lookup(
            self.new,
            self.pos,
            self.offset,
            state,
            self.ids,
            1,
            skip=False,
            diagnostics=None,
            text_vocab=VOCAB,
        )


def prepare(ids, segment):
    # Raw ID creation and the ordinary binary merges are identical on both paths.
    cuts, past = [], None
    for i in range(0, ids.size(1), segment):
        x = ids[:, i : i + segment].to(torch.int32).reshape(1, -1, 16)
        past = archive.Pages.append(past, x)
        a = i // 16
        cuts.append(Cut(x, torch.arange(a, a + x.size(1), 2), a, past))
    return cuts


def compare(ids, cuts):
    packed = shortlists(ids, text_vocab=VOCAB)
    reference = None
    mismatch = 0
    old = -1
    for cut in cuts:
        result, reference = cut.apply(lexical, reference)
        begin = cut.offset // 2
        expected = result[..., :16]
        require(
            (expected.ge(-1) & expected.lt(cut.pos[None, :, None] - 1).logical_or(expected.eq(-1)))
            .all()
            .item(),
            "noncausal native choice",
        )
        actual = packed[:, begin : begin + cut.pos.numel()]
        mismatch += int((expected != actual).sum())
        old = max(old, int(expected.max()))
    require(mismatch == 0, "changed ordered shortlist")
    return dict(
        entries=packed.numel(),
        differences=mismatch,
        largest_selected=old,
        bytes=packed.untyped_storage().nbytes(),
        checksum=sha256(packed.numpy().tobytes()).hexdigest(),
    )


def native(cuts, sweeps):
    # Real input snapshots for the last complete forward and the reverse visit.
    for i in range(sweeps - 1):
        state = None
        snapshots = []
        for cut in cuts:
            if i == sweeps - 2:
                snapshots.append(state)
            _, state = cut.apply(lexical, state)
    del state
    for cut in reversed(cuts):
        cut.apply(lexical, snapshots.pop())


def saved(ids, segment, cuts, sweeps):
    # Include narrowing/decoding, construction and all segment checks in this arm.
    row = _Row(SimpleNamespace(cfg=SimpleNamespace(text_vocab=VOCAB)))
    row.build(ids, segment)
    for cut in cuts:
        cut.apply(row, None)
    row.done = row.ce_seen = True
    if sweeps == 3:
        for cut in cuts:
            cut.apply(row, None)
    for cut in reversed(cuts):
        cut.apply(row, None)
    require(row.counts.replay == (sweeps - 1) * len(cuts), "missing lookup replay")


def measure(spec):
    n, shape, segment, sweeps = spec
    ids = fixture(n, shape)
    cuts = prepare(ids, segment)
    actual = compare(ids, cuts)
    require(
        all(len(c.ids.chunks) == (j + 1).bit_count() for j, c in enumerate(cuts)),
        "nonbinary history",
    )
    functions = {
        "native": lambda: native(cuts, sweeps),
        "saved": lambda: saved(ids, segment, cuts, sweeps),
    }
    for work in functions.values():
        work()
    timings = []
    for order in cost.ORDERS:
        t = {}
        for name in order:
            start = process_time_ns()
            functions[name]()
            t[name] = process_time_ns() - start
        timings.append(t)
    return dict(
        n=n,
        shape=shape,
        segment=segment,
        sweeps=sweeps,
        observed=actual,
        payload=cost.budget(n, segment, sweeps),
        timings_ns=timings,
    )


def main():
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--length", type=int, choices=cost.WIDTHS, required=True)
    args = cli.parse_args()
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1
        and args.out.is_absolute()
        and not args.out.exists()
        and not args.out.is_symlink()
        and not args.out.resolve().is_relative_to(Path(__file__).resolve().parents[3]),
        "run single-thread CPU, using a new external output file",
    )
    source = {
        p: sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
        for p in ("DESIGN.md", "cost.py", "plan.py", "runtime.py", "benchmark.py")
    }
    cells = []
    for spec in cost.sweep_grid():
        if spec[0] == args.length:
            cell = measure(spec)
            cells.append(cell)
            print("completed", *spec, "differences", cell["observed"]["differences"], flush=True)
    record = dict(
        length=args.length,
        source=source,
        torch=str(torch.__version__),
        protocol="lexical-route-bench-v1",
        device="cpu",
        threads=1,
        synthetic=True,
        clock="process_time_ns",
        hardware_qualified=False,
        orders=cost.ORDERS,
        cells=cells,
    )
    with args.out.open("x") as f:
        print(json.dumps(record, sort_keys=True, allow_nan=False, indent=2), file=f)


if __name__ == "__main__":
    main()
