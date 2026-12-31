"""Combine two complete pre-exposure records. Release only aggregate statistics."""

from argparse import ArgumentParser
from pathlib import Path
import json

import torch
from restart_audit import read, check, file_hash, digest
from reader_transfer_131 import effects as paired
from . import capture, effects


def replay(root, pilot, source, private, witness, receipt):
    endpoints = {}
    matrices = []
    for i, step in enumerate((10882, 11394)):
        pin, signed = capture.SOURCE[step]
        ref = read(capture.HERE.parent / f"source_131/evidence/step-{step}.json", pin)
        binding, docs = capture.recover(root, pilot, step, source[i], pin, signed, private[i],
                                        receipt=receipt[i], replay=True)
        check(digest(read(witness[i][0], witness[i][1])) == digest(binding)
              and binding["receipt"] == receipt[i] and ref["receipt"] == signed
              and binding["snapshot"] == ref["binding"]["checkpoint"]
              and binding["ordered"] == ref["ordered"], "changed evidence")
        endpoints[str(step)] = binding
        matrices.append(effects.measure(*docs))
    a, b = endpoints.values()
    check(a["ordered"] == b["ordered"] and a["snapshot"] != b["snapshot"]
          and a["implementation"] == b["implementation"], "unmatched histories or reader")
    d = effects.comparison(*matrices)
    controls = {}
    for step, label in ((10882, "earlier"), (11394, "primary")):
        ref = read(capture.HERE.parent / f"source_131/evidence/step-{step}.json",
                   capture.SOURCE[step][0])
        controls[label] = effects.crosscheck(d[label], ref["results"]["effects"])
    return dict(version="aged-linear-contrast-v1", endpoints=endpoints, step=11394,
                seed=42, draws=10000, pairs=36, domains=dict(en=3, math=33), targets=18432,
                source_checks=controls, split="scheduled_training",
                eligible_for_selection=False, results=d,
                code={name: file_hash(Path(src)) for name, src in (
                    ("analysis", __file__), ("estimands", effects.__file__),
                    ("paired", paired.__file__))})


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("source", "private", "archive"):
        p.add_argument("--" + name, type=Path, nargs=2, required=True)
    for name in ("receipt", "pins"):
        p.add_argument("--" + name, nargs=2, required=True)
    args = vars(p.parse_args())
    args["witness"] = list(zip(args.pop("archive"), args.pop("pins"), strict=True))
    print(json.dumps(replay(**args), sort_keys=True, indent=2, allow_nan=False))
