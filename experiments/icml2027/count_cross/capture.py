"""Measure the missing state-count cell and reconstruct the three existing ones."""

import json
from pathlib import Path

import numpy as np
import torch

from aged_linear import capture as previous, table as old_table, records as old_records
from confirmation_training.binding import bind
from restart_audit import check, digest, file_hash, read
from scope_mix import capture as base
from . import observation, records

HERE = Path(__file__).resolve().parent
DESIGN = "d47f2593331180217444694aa65c225a9c51470ebc86f9b3021132972dbd732a"
PREVIOUS = "7d87596fca899d42940e86d2de31e6e2b85cb8709198b83c17078a9927a2b55f"
SOURCE = previous.SOURCE


def sources():
    check(
        file_hash(HERE / "DESIGN.md") == DESIGN
        and tuple(base.AUDITS) == records.AUDITS,
        "changed scope",
    )
    return {
        **previous.sources(),
        **{
            name: file_hash(HERE.parent / name)
            for name in (
                "count_cross/capture.py",
                "count_cross/records.py",
                "count_cross/observation.py",
                "aged_linear/table.py",
                "source_131_verify/__init__.py",
            )
        },
    }


def earlier_rows(folder, parent, old, step):
    path = previous.HERE / "comparison.json"
    old_table.audit(path, PREVIOUS)
    reference = read(path, PREVIOUS)["endpoints"][str(step)]
    stored, _ = base.prior.snapshot(folder, reference["receipt"], True)
    spec = dict(
        version="aged-linear-v1",
        implementation=previous.sources(),
        design=previous.DESIGN,
        reference=digest(parent),
        native=parent["native"],
        ordered=parent["ordered"],
    )
    check(
        len(stored) == 37
        and digest(spec) == digest(stored[0]) == reference["binding"]
        and parent["native"]["checkpoint"] == reference["snapshot"]
        and parent["ordered"] == reference["ordered"],
        "different earlier histories",
    )
    return reference, [
        old_records.decode(i, x, old[i])[0] for i, x in enumerate(stored[1:])
    ]


def recover(
    root,
    pilot,
    step,
    source,
    expected,
    source_receipt,
    private,
    previous_private,
    receipt=None,
    replay=False,
):
    check(
        type(step) is int
        and step in SOURCE
        and SOURCE[step] == (expected, source_receipt)
        and torch.get_num_threads() == 1
        and torch.get_default_device() == torch.device("cpu"),
        "wrong checkpoint or process",
    )
    check(
        all(path.resolve() == path for path in (source, private, previous_private))
        and len({source, previous_private, private}) == 3
        and all(
            parent not in private.parents and private not in parent.parents
            for parent in (source, previous_private)
        ),
        "private archives overlap",
    )
    parent, docs, old, _ = base.authenticate(
        root, pilot, step, source, expected, source_receipt
    )
    anchor, controls = earlier_rows(previous_private, parent, old, step)
    binding = dict(
        version="count-cross-capture-v1",
        implementation=sources(),
        design=DESIGN,
        reference=digest(parent),
        native=parent["native"],
        ordered=parent["ordered"],
        previous=PREVIOUS,
        previous_receipt=anchor["receipt"],
    )

    def decode(index, record, source_row):
        return records.decode(index, record, source_row, controls[index])

    if not replay:
        private.mkdir(mode=0o700, exist_ok=True)
        if not (private / "bind.json").exists():
            check(
                receipt is None
                and not any(private.iterdir())
                and not private.stat().st_mode & 0o077,
                "fresh private capture required",
            )
            previous.PARENT.custody.emit(private / "bind.json", binding)
    saved, chain = base.prior.snapshot(private, receipt, replay)
    check(digest(saved[0]) == digest(binding), "different capture")
    rows = [decode(i, row, old[i]) for i, row in enumerate(saved[1:])]
    if len(rows) < 36:
        check(not replay, "incomplete replay")
        append = bind(
            base.append, observation=observation, encode=records.encode, decode=decode
        )
        append(root, private, binding, docs, old, rows, chain)
    raw, checks = zip(*rows, strict=True)
    audits = sum(checks, [])
    check(
        len(rows) == 36
        and len(audits) == 8
        and sources() == binding["implementation"]
        and file_hash(previous.HERE / "comparison.json") == PREVIOUS,
        "source changed or incomplete",
    )
    witness = dict(
        step=step,
        design=DESIGN,
        receipt=chain.hexdigest(),
        source=expected,
        source_receipt=source_receipt,
        previous=PREVIOUS,
        previous_receipt=anchor["receipt"],
        snapshot=binding["native"]["checkpoint"],
        ordered=binding["ordered"],
        implementation=binding["implementation"],
        binding=digest(binding),
        pairs=36,
        histories=72,
        matched_targets=18432,
        common_losses=18432 * 2 * 3 * 2,
        audits=len(audits),
        background_min=min(x["background_min"] for x in audits),
        background_max=max(x["background_max"] for x in audits),
        mass_min=min(x["mass_min"] for x in audits),
        mass_max=max(x["mass_max"] for x in audits),
        max_absolute=max(x["split_max_abs"] for x in audits),
        max_scaled=max(x["split_max_scaled"] for x in audits),
        future_mutations=sum(x["mutations_checked"] for x in audits),
    )
    return witness, np.stack(raw)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = base.parser()
    parser.add_argument("--previous-private", type=Path, required=True)
    artifact, _ = recover(**vars(parser.parse_args()))
    print(json.dumps(artifact, sort_keys=True, indent=2, allow_nan=False))
