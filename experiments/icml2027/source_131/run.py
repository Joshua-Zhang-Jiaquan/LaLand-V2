"""Authenticated CPU-only reciprocal F2 experiment on scheduled training members."""

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from cycle_four_audit import gates
from donor_65 import run as parent
from donor_65.members import read, require, sha
from source_far import observation as prior
from window_gain import digest

from . import FIRST, LENGTH, SHORT, STEPS, TARGETS, analysis, inputs, observation

HERE = Path(__file__).resolve().parent
INPUTS = "30a8c01a90638f8b64ab94e5e520a23a3ee39e7cc69afc9b367389bf7c1e9a2d"
FILES = ["bind.json"] + [f"pair-{i:02d}.json" for i in range(analysis.PAIRS)]
snapshot = bind(parent.archive.snapshot, FILES=FILES)
CAPS = {10882: SHORT, 11394: LENGTH}


def encode(i, loss, flags, routes):
    require(
        type(i) is int
        and 0 <= i < analysis.PAIRS
        and loss.dtype == np.float32
        and loss.shape == (2, analysis.SCORES, TARGETS)
        and flags.dtype == np.bool_
        and flags.shape == (2, analysis.MARKS, 8)
        and np.asarray(routes).shape == (2, 3, 8, 2),
        "bad private payload",
    )
    return dict(
        index=i,
        likelihood=base64.b64encode(loss.astype("<f4", copy=False).tobytes()).decode(
            "ascii"
        ),
        flags=flags.tolist(),
        ordered=digest(routes),
    )


def decode(i, record):
    require(
        set(record) == {"index", "likelihood", "flags", "ordered"}
        and gates.is_hash(record["ordered"])
        and type(record["index"]) is int
        and record["index"] == i
        and 0 <= i < analysis.PAIRS
        and type(record["likelihood"]) is str,
        "misplaced record",
    )
    raw = np.frombuffer(
        base64.b64decode(record["likelihood"], validate=True), dtype="<f4"
    )
    flags = np.asarray(record["flags"])
    require(
        raw.size == 2 * analysis.SCORES * TARGETS
        and np.isfinite(raw).all()
        and (raw >= 0).all()
        and flags.shape == (2, analysis.MARKS, 8)
        and flags.dtype == np.bool_,
        "incorrect measurements",
    )
    return raw.reshape(2, analysis.SCORES, TARGETS), flags, record["ordered"]


def admit(root, reference):
    """Only a successful 131K promotion probe permits the 65K extrapolation."""
    step = reference["step"]
    require(
        type(step) is int
        and step in STEPS
        and step < FIRST
        and reference["cap"] == CAPS[step]
        and reference["seed"] == 42
        and reference["ticket"] == parent.window.TICKET
        and reference["split"] == "development"
        and set(reference["readers"]) in ({"F2"}, set(parent.window.ARMS))
        and reference["readers"]["F2"]["reported_gate"] is True
        and not reference["readers"]["F2"]["blocked"],
        "invalid or unpromoted checkpoint",
    )
    registration = parent.window.TICKET
    ticket = gates.read(
        gates._file(root / "locks/iterative-v4", registration + ".json")
    )
    arm = "F2"
    pin = reference["readers"][arm]["checkpoint"]
    saved, _ = parent.window.take(root, arm, step, ticket, pin)
    require(saved == reference["readers"][arm], "F2 evidence changed")
    directory = root / "results" / ("iterative-v4-" + arm.lower() + "-s42")
    pin = None
    records = []
    for cursor in (128, 8834, 10882, 11394):
        if cursor > step:
            break
        trial = gates.audit(
            directory, cursor, ticket=ticket, expected=registration, parent=pin
        )
        require(
            trial["arm"] == arm
            and trial["through"] == cursor
            and trial["passed"] is (None if cursor == 128 else True),
            "inconsistent gate chain",
        )
        if cursor >= 10882:
            gate = trial["gates"][-1]
            require(
                gate["step"] == cursor
                and gate["width"] == CAPS[cursor]
                and gate["passed"] is True
                and gate["primary"] is True
                and gate["probe_131072"] is (True if cursor == 10882 else None),
                "missing 131K permission",
            )
        pin = trial["chain"]
        records.append(pin)
    return {arm: records}


def implementation():
    return digest(
        [
            sha(Path(f))
            for f in (
                __file__,
                HERE / "DESIGN.md",
                HERE / "__init__.py",
                analysis.__file__,
                inputs.__file__,
                HERE / "roster.py",
                observation.__file__,
                prior.__file__,
                parent.score.__file__,
                parent.score.addresses.__code__.co_filename,
                parent.archive.__file__,
                parent.intervention.__file__,
                parent.window.__file__,
                gates.__file__,
                gates.dev.__file__,
                parent.fractions.__code__.co_filename,
            )
        ]
    )


def attach(root, pilot, step, profile, expected):
    reference = read(profile, expected)
    require(
        type(step) is int and step in STEPS and step == reference["step"],
        "wrong endpoint",
    )
    chains = admit(root, reference)
    metadata, docs, labels, repeats = inputs.select(pilot)
    require(
        metadata == read(HERE / "inputs.json", INPUTS)
        and len(docs) == analysis.PARENTS,
        "altered assignment",
    )
    analysis.layout(labels, repeats)
    header = dict(
        version="source-131-f2-v1",
        split="training",
        not_before=FIRST,
        seed=42,
        arm="F2",
        step=step,
        trained=CAPS[step],
        scored=LENGTH,
        profile=expected,
        gate_chains=chains,
        inputs=INPUTS,
        checkpoint=reference["readers"]["F2"]["checkpoint"],
        reader=parent.custody.implementation(4),
        sources=implementation(),
        precision="cpu-bf16",
        numpy=str(np.__version__),
        torch=str(torch.__version__),
    )
    return header, docs, labels, repeats


def observe(root, private, header, docs, chain, rows):
    step = header["step"]
    path = root / "results" / "iterative-v4-f2-s42" / f"step-{step:06d}.pt"
    model, identity = parent.load(path, header["checkpoint"], CAPS[step])
    require(
        identity["cycle"] == 4
        and identity["arm"] == "F2"
        and identity["step"] == step
        and identity["seed"] == 42
        and step < FIRST,
        "wrong identity",
    )
    audit = set(np.cumsum([0] + [n for _, n in analysis.LAYOUT[:-1]]))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for j in range(len(rows), analysis.PAIRS):
            data = np.stack(
                [np.frombuffer(d, dtype="<u4") for d in docs[2 * j : 2 * j + 2]]
            )
            x = torch.from_numpy(data.astype(np.int64))
            loss, flags, routes = observation.measure(model, x, audit=j in audit)
            record = encode(j, loss, flags, routes)
            result = decode(j, record)
            path = private / FILES[j + 1]
            parent.custody.emit(path, record)
            require(record == parent.custody.consume(chain, path), "changed write")
            rows.append(result)
            print(
                j + 1,
                "pairs complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )


def recover(root, pilot, private, step, profile, expected, receipt=None, replay=False):
    header, docs, labels, repeats = attach(root, pilot, step, profile, expected)
    if not replay:
        private.mkdir(exist_ok=True, parents=True, mode=0o700)
        if not (private / "bind.json").exists():
            require(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "fresh private archive required",
            )
            parent.custody.emit(private / "bind.json", header)
    stored, chain = snapshot(private, receipt, replay)
    require(stored[0] == header, "changed binding")
    rows = [decode(i, r) for i, r in enumerate(stored[1:])]
    if len(rows) < analysis.PAIRS:
        require(not replay, "incomplete replay")
        observe(root, private, header, docs, chain, rows)
    values, markers, addresses = zip(*rows, strict=True)
    loss, flags = np.concatenate(values), np.concatenate(markers)
    summary = dict(
        binding=header,
        receipt=chain.hexdigest(),
        results=analysis.report(loss, flags, labels, repeats),
        ordered=digest(addresses),
    )
    return summary, loss, flags, labels, repeats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "private", "profile"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--step", required=True, type=int, choices=STEPS)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    report, *_ = recover(**vars(parser.parse_args()))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
