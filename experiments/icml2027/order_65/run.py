"""Reproduce published inputs, generating a private sequence of matched decisions."""

from pathlib import Path
import argparse
import gc
import json
import sys

import numpy as np
import torch
from confirmation_training.binding import bind
from cued_gate import reader, lookup
from donor_65 import run as parent
from donor_65.members import require, read, sha, LANGUAGES, CROP
from window_gain import digest
from . import OUTCOMES, READERS, analyze, policy

HERE = Path(__file__).parent
FILES = ["bind.json"] + [f"record-{i:02d}.json" for i in range(80)]
snapshot = bind(parent.archive.snapshot, FILES=FILES)


def verify_panel(root, pilot):
    base = read(parent.BASE, parent.PARENT)
    from cycle_four_audit.gates import _file
    from data import read as data_read
    from evaluation.long_context import digest as commitment

    ticket = data_read(
        _file(root / "locks/iterative-v4", parent.window.TICKET + ".json")
    )
    require(commitment(ticket) == parent.window.TICKET, "ticket mismatch")
    _, _, groups, _ = parent.members.inventory(pilot)
    bundle = parent.Bundle(pilot / "long-dev")
    plans = []
    for d in (0, 1):
        for j, location in enumerate(groups[d]):
            x, y, pos = parent.dev.probe(
                bundle.x[location], CROP, j, 4200 + d * 100 + j
            )
            require(
                x.shape == (4, CROP - 32) and y.shape == (4, 4), "invalid paired panel"
            )
            plans.append((x, y, pos))
    pins = {}
    references = {}
    for arm in READERS:
        ref = base["readers"][arm]
        info, observed = parent.window.take(root, arm, 8954, ticket, ref["checkpoint"])
        require(
            info == ref and not info["blocked"] and len(observed["trials"]) == 40,
            "profile mismatch",
        )
        pins[arm] = ref["checkpoint"]
        cases = []
        for i, (row, (x, y, pos)) in enumerate(
            zip(observed["trials"], plans, strict=True)
        ):
            require(
                row["id"] == i % 20
                and row["domain"] == LANGUAGES[i // 20]
                and row["span"] == CROP
                and row["source"] == parent.dev._digest(x)
                and row["gap"] == CROP - 40 - (pos + 12),
                "trial drift",
            )
            cases.append([row[k] for k in OUTCOMES])
        references[arm] = cases
    header = dict(
        protocol="paired-65k-priority-v1",
        seed=42,
        step=8954,
        profile=parent.PARENT,
        checkpoints=pins,
        inputs=digest(
            [(parent.dev._digest(x), parent.dev._digest(y), pos) for x, y, pos in plans]
        ),
        reference=digest(references),
        reader=parent.custody.implementation(4),
        implementation=digest(
            [
                sha(Path(f))
                for f in (
                    __file__,
                    HERE / "DESIGN.md",
                    HERE / "__init__.py",
                    policy.__file__,
                    lookup.__file__,
                    reader.__file__,
                    reader.base.__file__,
                    policy.candidates.__code__.co_filename,
                    policy.coverage.__file__,
                    policy.coverage.base.__file__,
                    policy.coverage.base.oracle.__code__.co_filename,
                    policy.linked.__file__,
                    parent.dev.probe.__code__.co_filename,
                    parent.window.__file__,
                    parent.fractions.__code__.co_filename,
                )
            ]
        ),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )
    return header, plans, references


def observe(root, arm, pin, plans, private, chain, rows):
    off = READERS.index(arm) * 40
    checkpoint = (
        root / "results" / ("iterative-v4-" + arm.lower() + "-s42") / "step-008954.pt"
    )
    model, identity = parent.load(checkpoint, pin, CROP)
    require(
        identity["arm"] == arm and identity["step"] == 8954 and identity["cycle"] == 4,
        "model identity drift",
    )
    alternate = reader.view(model)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for j in range(len(rows) - off, 40):
            x, y, _ = plans[j]
            record = policy.grade(j, x, y, model, alternate)
            dest = private / FILES[len(rows) + 1]
            parent.custody.emit(dest, record)
            require(
                record == parent.custody.consume(chain, dest), "private record changed"
            )
            rows.append(record)
            print(
                len(rows),
                "backgrounds complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )


def run(root, pilot, private, receipt=None, replay=False):
    header, plans, references = verify_panel(root, pilot)
    if not replay:
        private.mkdir(exist_ok=True, parents=True, mode=0o700)
        if not (private / "bind.json").exists():
            require(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "new directory required",
            )
            parent.custody.emit(private / "bind.json", header)
    cache, chain = snapshot(private, receipt, replay)
    require(cache[0] == header, "different source or checkpoint")
    rows = cache[1:]
    for i, arm in enumerate(READERS):
        if len(rows) < 40 * (i + 1):
            require(not replay and len(rows) >= 40 * i, "missing background")
            observe(root, arm, header["checkpoints"][arm], plans, private, chain, rows)
            gc.collect()
    results = analyze(dict(F2=rows[:40], H2=rows[40:]), references)
    return dict(binding=header, receipt=chain.hexdigest(), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "root", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--receipt")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), allow_nan=False, indent=2, sort_keys=True
        )
    )
