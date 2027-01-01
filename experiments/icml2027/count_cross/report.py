"""Reference-check the two paired count interventions before disclosing any aggregates."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from restart_audit import read, check, file_hash, digest
from . import capture, effects, table


def replay(root, pilot, source, previous_private, private, witness, receipt):
    endpoints = {}
    matrices = []
    prev = read(capture.previous.HERE / "comparison.json", capture.PREVIOUS)
    check(
        capture.PREVIOUS == table.PREVIOUS
        and len({*source, *previous_private, *private}) == 6,
        "same archive for multiple roles",
    )
    code = {name: file_hash(capture.HERE / name) for name in table.SOURCES}
    for i, step in enumerate((10882, 11394)):
        pin, signed = capture.SOURCE[step]
        binding, raw = capture.recover(
            root,
            pilot,
            step,
            source[i],
            pin,
            signed,
            private[i],
            previous_private[i],
            receipt=receipt[i],
            replay=True,
        )
        check(
            digest(read(*witness[i])) == digest(binding)
            and binding["receipt"] == receipt[i]
            and binding["previous_receipt"] == prev["endpoints"][str(step)]["receipt"]
            and binding["snapshot"] == prev["endpoints"][str(step)]["snapshot"]
            and binding["ordered"] == prev["endpoints"][str(step)]["ordered"],
            "prior checkpoint, ordering or receipt changed",
        )
        endpoints[str(step)] = binding
        matrices.append(raw)
    a, b = endpoints.values()
    check(
        a["snapshot"] != b["snapshot"]
        and a["receipt"] != b["receipt"]
        and a["ordered"] == b["ordered"]
        and a["implementation"] == b["implementation"],
        "unmatched endpoints",
    )
    results = effects.comparison(*matrices)
    table.arithmetic(results, prev["results"])
    check(
        code == {name: file_hash(capture.HERE / name) for name in table.SOURCES},
        "source drift",
    )
    return dict(
        version="count-cross-v1",
        primary=11394,
        earlier=10882,
        seed=42,
        arm="F2",
        draws=10000,
        pairs=36,
        domains=dict(en=3, math=33),
        targets=18432,
        split="scheduled_training",
        eligible_for_selection=False,
        previous=capture.PREVIOUS,
        design=capture.DESIGN,
        code=code,
        endpoints=endpoints,
        results=results,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("source", "private", "previous-private", "archive", "receipt", "pins"):
        p.add_argument(
            "--" + name,
            type=str if name in ("receipt", "pins") else Path,
            nargs=2,
            required=True,
        )
    args = vars(p.parse_args())
    args["witness"] = list(zip(args.pop("archive"), args.pop("pins"), strict=True))
    print(json.dumps(replay(**args), sort_keys=True, indent=2, allow_nan=False))
