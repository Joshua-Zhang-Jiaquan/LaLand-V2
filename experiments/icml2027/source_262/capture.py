"""Authenticated training case study. Save intermediate scores only in the private archive."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from donor_65 import run as parent
from donor_65.members import read, require, sha
from source_far import observation as prior
from window_gain import digest

from . import eligibility, inputs, observation, roster

HERE = Path(__file__).resolve().parent
INPUTS = "ed6ff3682f05a9670592a69f6e9955964a1a1d32ebdd1bdb6083af64df8eb324"
FILES = ["bind.json"] + [f"pair-{i:02d}.json" for i in range(4)]
snapshot = bind(parent.archive.snapshot, FILES=FILES)
SIZES = (262144, 266240, 266240)


def code():
    return digest(
        [
            sha(Path(p))
            for p in (
                __file__,
                inputs.__file__,
                roster.__file__,
                eligibility.__file__,
                observation.__file__,
                prior.__file__,
                parent.score.__file__,
                parent.archive.__file__,
                parent.custody.__file__,
                parent.intervention.__file__,
                parent.score.addresses.__code__.co_filename,
                parent.window.__file__,
                eligibility.identity.__code__.co_filename,
                eligibility.gates.__file__,
                eligibility.gates.dev.__file__,
                HERE / "DESIGN.md",
            )
        ]
    )


def work(index, reads):
    out = Counter()
    for _ in range(2):
        for size in SIZES:
            out.update(observation.expected(size, reads, index == 0))
    return dict(out)


def decode(record, index, reads):
    require(
        type(index) is int
        and 0 <= index < 4
        and type(reads) is int
        and reads in (1, 2)
        and set(record) == {"pair", "data", "routes", "work"}
        and record["pair"] == index
        and type(record["pair"]) is int
        and record["work"] == work(index, reads),
        "wrong observation order or cost",
    )
    data = base64.b64decode(record["data"], validate=True)
    require(
        base64.b64encode(data).decode("ascii") == record["data"]
        and len(data) == 2 * 3 * reads * 2 * 256 * 4,
        "wrong score shape",
    )
    losses = np.frombuffer(data, dtype="<f4").reshape(2, 3, reads, 2, 256)
    require(np.isfinite(losses).all() and losses.min() >= 0, "invalid loss")
    routes = record["routes"]
    require(type(routes) is list and len(routes) == 2, "wrong pair")
    for source in routes:
        require(type(source) is list and len(source) == 3, "missing history")
        for selected, size in zip(source, SIZES, strict=True):
            require(
                type(selected) is list and len(selected) == 8, "incomplete addresses"
            )
            for j, pages in enumerate(selected):
                limit = (size - 256 + 32 * j) // 16 - 1
                require(
                    type(pages) is list
                    and len(pages) == 2
                    and pages[0] != pages[1]
                    and all(type(k) is int and 0 <= k < limit for k in pages),
                    "noncausal or duplicate page",
                )
    return losses


def collect(net, pair, index):
    count = Counter()
    values, choices = [], []
    for source in pair:
        require(
            len(source) == 3 and len({x[-1024:] for x in source}) == 1,
            "labels changed across histories",
        )
        output, routes = [], []
        for raw, length in zip(source, SIZES, strict=True):
            require(len(raw) == length * 4, "wrong input size")
            x = torch.from_numpy(np.frombuffer(raw, dtype="<u4").astype(np.int64))[None]
            score, selected, cost = observation.measure(net, x, audit=index == 0)
            count.update(cost)
            output.append(score)
            routes.append(selected)
        values.append(output)
        choices.append(routes)
    scores = np.array(values)
    require(scores.dtype == np.float32, "unexpected dtype")
    data = base64.b64encode(scores.astype("<f4", copy=False).tobytes()).decode("ascii")
    result = dict(pair=index, data=data, routes=choices, work=dict(count))
    require(
        np.array_equal(scores, decode(result, index, net.cfg.rounds)),
        "encoding mismatch",
    )
    return result


def attach(root, pilot, arm, step, boundary, chain):
    require(torch.get_num_threads() == 1, "one CPU thread only")
    stage = eligibility.admit(root, arm, step, boundary, chain)
    verified, docs = inputs.select(pilot)
    require(
        verified == read(HERE / "inputs.json", INPUTS)
        and verified["min_distance"] == 262145
        and verified["cross_domain"] is True
        and verified["target_count"] == 2048
        and len(docs) == 4,
        "changed training case design",
    )
    header = dict(
        version="intact-source-262-v1",
        inputs=INPUTS,
        precision="cpu-bf16",
        seed=42,
        step=step,
        arm=arm,
        split="training",
        eligible_for_selection=False,
        training_decision=stage,
        reader=parent.custody.implementation(4),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        code=code(),
    )
    return header, docs


def recover(
    *, root, pilot, arm, step, boundary, chain, private, receipt=None, replay=False
):
    header, docs = attach(root, pilot, arm, step, boundary, chain)
    if not replay:
        private.mkdir(exist_ok=True, parents=True, mode=0o700)
    require(
        private.is_dir()
        and not private.is_symlink()
        and not (private.stat().st_mode & 0o077)
        and not private.resolve().is_relative_to(HERE.parents[2]),
        "require a private archive outside the checkout",
    )
    if not replay and not (private / "bind.json").exists():
        require(
            not any(private.iterdir()) and receipt is None, "require an empty directory"
        )
        parent.custody.emit(private / "bind.json", header)
    records, witness = snapshot(private, receipt, replay)
    require(records[0] == header, "changed private binding")
    reads = 1 if arm == "F1" else 2
    losses = [decode(row, i, reads) for i, row in enumerate(records[1:])]
    if len(losses) < len(docs):
        require(not replay, "incomplete replay")
        folder = root / "results" / f"iterative-v4-{arm.lower()}-s42"
        path = folder / f"step-{step:06d}.pt"
        known = header["training_decision"]["identity"]
        model, identity = parent.load(
            path, known["checkpoint"], eligibility.WIDTHS[step]
        )
        require(identity == known and model.cfg.rounds == reads, "checkpoint changed")
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for i in range(len(losses), len(docs)):
                row = collect(model, docs[i], i)
                dest = private / FILES[i + 1]
                parent.custody.emit(dest, row)
                require(row == parent.custody.consume(witness, dest), "archive drift")
                records.append(row)
                losses.append(decode(row, i, reads))
                print(
                    i + 1,
                    "pairs complete receipt=" + witness.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
    total = Counter()
    for row in records[1:]:
        total.update(row["work"])
    require(len(losses) == 4 and len(records) == 5, "missing observations")
    report = dict(
        binding=header,
        receipt=witness.hexdigest(),
        work=dict(total),
        ordered_routes=digest([x["routes"] for x in records[1:]]),
    )
    return report, np.stack(losses)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=eligibility.ARMS, required=True)
    parser.add_argument("--step", type=int, choices=eligibility.STEPS, required=True)
    for name in ("boundary", "chain"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    result, _ = recover(**vars(parser.parse_args()))
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
