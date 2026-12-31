"""Read the two authenticated F2 snapshots with one shared age boundary."""

import json
from pathlib import Path
import numpy as np
import torch

from confirmation_training.binding import bind
from restart_audit import check, digest, file_hash
from scope_mix import capture as base
from . import observation
from .records import AUDITS, decode, encode

HERE = Path(__file__).resolve().parent
DESIGN = "ad2969a50b5129849fd5ff70fa1f07c4796dd790904a738ab503e449db157c94"
SOURCE = {
    10882: ("b7fe18366a7e27810f0d31ddc5c42b0f506c5ab33d36c6f89995ab9f74c1b00a", "0371f1946512d41394ba48475203fd545d536b980057a6064d5bfbe7231e1cff"),
    11394: ("e02808388ad10ffefa55dea53fc04261da29bbae8613a9a4220a1dae6abcbd8b", "b1480525a37c9e003c3aea4c8371187cfbc3407e2ce59aea9253a256a9c48d88"),
}
PARENT = base.prior.parent
append = bind(base.append, observation=observation, encode=encode, decode=decode)


def sources():
    check(file_hash(HERE / "DESIGN.md") == DESIGN and tuple(base.AUDITS) == AUDITS,
          "changed study")
    return {k: file_hash(HERE.parent / k) for k in (
        "aged_linear/capture.py", "aged_linear/observation.py", "aged_linear/records.py",
        "source_131/observation.py", "source_131/run.py", "scope_mix/capture.py",
        "scope_pages/__init__.py", "confirmation_training/binding.py",
        "donor_65/score.py", "remote_cues/intervention.py",
        "architecture/network.py", "architecture/decoder.py", "architecture/memory.py",
        "cycle_four/reader.py", "iterative/reader.py", "architecture/lexical.py",
        "architecture/archive.py", "copy_state/dense.py", "dual_greedy/f2.py",
    )}


def recover(root, pilot, step, source, expected, source_receipt, private, receipt=None,
            replay=False):
    check(type(step) is int and step in SOURCE and SOURCE[step] == (expected, source_receipt)
          and torch.get_num_threads() == 1, "wrong source or thread count")
    parent, docs, old, _ = base.authenticate(root, pilot, step, source, expected, source_receipt)
    binding = dict(version="aged-linear-v1", implementation=sources(), design=DESIGN,
                   reference=digest(parent), native=parent["native"], ordered=parent["ordered"])
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            check(not private.is_symlink() and receipt is None and not any(private.iterdir()),
                  "fresh private capture required")
            PARENT.custody.emit(private / "bind.json", binding)
    saved, chain = base.prior.snapshot(private, receipt, replay)
    check(digest(saved[0]) == digest(binding), "private receipt is for a different study")
    rows = [decode(j, row, old[j]) for j, row in enumerate(saved[1:])]
    if len(rows) < len(old):
        check(not replay, "incomplete analysis")
        append(root, private, binding, docs, old, rows, chain)
    raw, controls = zip(*rows, strict=True)
    audits = sum(controls, [])
    check(len(rows) == 36 and len(audits) == 8 and sources() == binding["implementation"],
          "incomplete capture")
    witness = dict(
        step=step, design=DESIGN, receipt=chain.hexdigest(),
        source=expected, source_receipt=source_receipt,
        snapshot=binding["native"]["checkpoint"], ordered=binding["ordered"],
        implementation=binding["implementation"], binding=digest(binding),
        pairs=len(rows), histories=2 * len(rows), matched_targets=512 * len(rows),
        audits=len(audits), background_min=min(x["background_min"] for x in audits),
        background_max=max(x["background_max"] for x in audits),
        mass_min=min(x["mass_min"] for x in audits), mass_max=max(x["mass_max"] for x in audits),
        max_absolute=max(x["split_max_abs"] for x in audits),
        max_scaled=max(x["split_max_scaled"] for x in audits),
        future_mutations=sum(x["mutations_checked"] for x in audits),
    )
    return witness, (np.stack(raw), np.stack([item[0] for item in old]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    cert, _ = recover(**vars(base.parser().parse_args()))
    print(json.dumps(cert, indent=2, sort_keys=True, allow_nan=False))
