"""Capture or replay the fixed directional contrasts from the existing training cohort."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import sys

from . import HERE, anchors, digest, fingerprint, require

FILES = ("bind.json", *(f"case-{i}.json" for i in range(8)))


def prepare(root, pilot, parent):
    pin = anchors()
    from ordinary_terms.source import historical

    reader = historical()
    from source_262 import capture

    # Re-run the original receipt and checkpoint decision checks with inference disabled.
    report, scores = capture.recover(
        root=root,
        pilot=pilot,
        arm="F2",
        step=11650,
        boundary=pin["boundary"],
        chain=pin["decision"],
        private=parent,
        receipt=pin["receipt"],
        replay=True,
    )
    require(
        digest(report) == pin["report"] and scores.shape == (4, 2, 3, 2, 2, 256),
        "changed earlier losses or identity",
    )
    original, witness = capture.snapshot(parent, pin["receipt"], True)
    audit, docs = capture.inputs.select(pilot)
    require(
        original[0] == report["binding"]
        and witness.hexdigest() == pin["receipt"]
        and audit == capture.read(capture.HERE / "inputs.json", capture.INPUTS)
        and report["binding"]["training_decision"]["identity"]["checkpoint"]
        == pin["checkpoint"],
        "wrong historical panel",
    )
    cohort = []
    for ix, pair in enumerate(docs):
        for k, source in enumerate(pair):
            cohort.append((source, original[ix + 1]["routes"][k], scores[ix, k]))
    header = dict(parent=pin["report"], reader=reader, program=program())
    return header, cohort, report["binding"]["training_decision"]["identity"]


def program():
    return digest(
        [
            fingerprint(HERE / p)
            for p in (
                "DESIGN.md",
                "__init__.py",
                "frames.py",
                "run.py",
                "observation.py",
                "table.py",
                "../opening_direction/__init__.py",
                "../aged_linear/observation.py",
                "../ordinary_terms/archive.py",
                "../ordinary_terms/source.py",
                "../confirmation_training/binding.py",
            )
        ]
    )


def freeze(root, cohort, known, start, push):
    import torch
    from source_262 import capture
    from .observation import measure

    file = root / "results/iterative-v4-f2-s42/step-011650.pt"
    require(file.resolve(strict=True) == file, "indirect payload")
    net, seen = capture.parent.load(
        file, known["checkpoint"], capture.eligibility.WIDTHS[11650]
    )
    require(seen == known and not net.training, "model identity mismatch")
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for i in range(start, 8):
            push(i, measure(net, *cohort[i], audit=i < 2))


def run(root, pilot, parent, private, receipt=None, replay=False):
    from confirmation_training.binding import bind
    from ordinary_terms import archive
    from distant_sums.custody import emit
    from . import frames, table

    private = archive.locations(private, root, pilot, parent)
    require(
        not private.is_relative_to(HERE.parents[2])
        and parent.resolve() == parent
        and parent.is_dir()
        and (not replay or receipt is not None),
        "wrong private paths",
    )
    header, cohort, known = prepare(root, pilot, parent)
    read = bind(archive.prefix, FILES=FILES)
    add = bind(archive.append, FILES=FILES)
    with archive.lease(private, receipt, writing=not replay):
        if receipt is None:
            chain = sha256()
            add(private, chain, 0, header, emit)
            receipt = chain.hexdigest()
        records, chain = read(private, header, receipt, complete=replay)
        for i, r in enumerate(records):
            frames.decode(r, *cohort[i][:2], i)
        if len(records) < 8:
            require(not replay, "missing records in replay")

            def push(i, result):
                z = frames.encode(result, *cohort[i][:2], i)
                add(private, chain, i + 1, z, emit)

            freeze(root, cohort, known, len(records), push)
        final = chain.hexdigest()
        data, second = read(private, header, final, complete=True)
        require(second.hexdigest() == final, "archive changed")
        value = frames.reduce(data, cohort)
    return table.validate(dict(table.header(), receipt=final, **value))


def main():
    p = ArgumentParser(allow_abbrev=False, description=__doc__)
    for item in ("root", "pilot", "parent", "private"):
        p.add_argument("--" + item, type=Path, required=True)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--receipt")
    result = run(**vars(p.parse_args()))
    sys.stdout.write(
        json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
