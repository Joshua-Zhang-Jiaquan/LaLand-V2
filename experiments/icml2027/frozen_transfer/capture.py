"""Replay the witnessed P2 fit and observe all registered synthetic transfer rows."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import torch

from equality_probe.run import signature
from equality_probe.summary import read
from frozen_pairs import _fresh
from frozen_pairs.capture import _controls, _freeze, _reference, extract
from frozen_pairs.protocol import SOURCE, need

from . import _write
from .protocol import addresses, cases, identity, score


@torch.no_grad()
def _observe(net, restored, item, errors):
    # One intact observation yields both feature types. Keep the four controls independent.
    result = extract(restored, item.q)
    _reference(net, item, result, "intact")
    pages = result.pages[:, -1].tolist()
    addresses(item, pages)
    z, _ = _reference(net, item, result, "no_memory")
    errors["no_memory"] = max(errors["no_memory"], (z.amax(0) - z.amin(0)).max().item())
    _controls(restored, item.q, result, errors)
    need(max(errors.values()) <= 2e-5, "failed transfer control")
    return result.raw, result.pooled, pages


def _panel(net, restored, panel, emit):
    errors = dict(permutation=0.0, future=0.0, no_memory=0.0)
    raw, pooled, selected = [], [], []
    for _, item in panel:
        x, y, pages = _observe(net, restored, item, errors)
        raw.append(x)
        pooled.append(y)
        selected.append(pages)
        if len(raw) % 24 == 0:
            emit(f"{len(raw)}/480 quartets verified")
    need(len(raw) == 480, "incomplete transfer panel")
    # Decode labels only after every independent observation and control has completed.
    bits, labels = [], []
    for (view, item), pages in zip(panel, selected, strict=True):
        values, targets = score(view, item, pages)
        bits.extend(values)
        labels.extend(targets)
    arrays = dict(
        raw=torch.cat(raw).numpy().astype("<f4", copy=False),
        pooled=torch.cat(pooled).numpy().astype("<f4", copy=False),
        bits=np.asarray(bits, dtype=np.uint8),
        labels=np.asarray(labels, dtype=np.uint8),
    )
    audit = dict(quartets=len(raw), ordered_pairs=sum(map(len, selected)), max_error=errors)
    return arrays, audit


def capture(source, expected, out, emit):
    _fresh(out)
    need(
        expected == SOURCE
        and source.resolve(strict=True) == source
        and source.is_file()
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized()
        and torch.get_default_dtype() == torch.float32
        and torch.get_default_device().type == "cpu",
        "require the pinned fit witness on one CPU thread",
    )
    torch.use_deterministic_algorithms(True)
    proof = identity()
    record = read(source, expected)
    panel = cases(proof["inventories"])
    net, restored = _freeze(record, proof["reader"], emit)
    arrays, audit = _panel(net, restored, panel, emit)
    need(
        all(signature(m) == proof["reader"]["after"] for m in (net, restored)),
        "frozen P2 changed during transfer",
    )
    return _write(out, arrays, audit, proof)


def main():
    cli = ArgumentParser(allow_abbrev=False, description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(
        capture(args.source, args.sha256, args.out, lambda x: print(x, file=sys.stderr, flush=True))
    )


if __name__ == "__main__":
    main()
