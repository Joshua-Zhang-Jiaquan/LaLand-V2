"""Frozen, single-threaded evaluation on the fixed member inventory."""

import argparse
import base64
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from context_value.__main__ import take
from cued_gate import development as cued
from cued_gate.reader import view
from cycle_four_audit.gates import _file
from data import read as json_read
from distant_sums import custody
from distant_sums.reader import load
from donor_65.members import read, require, sha
from donor_65 import score as reads
from evaluation.long_context import digest
from remote_cues import __main__ as archive
from window_gain import __main__ as window, fractions

from . import analysis, panel, score

HERE = Path(__file__).parent
SHORT = "f1d88a2f3cf25e3696a6a589f24f806ea551d715147d140f3c2cdf6fec59f3c3"
LONG = "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98"
FILES = ["bind.json"] + [f"item-{i:02d}.json" for i in range(72)]
snapshot = bind(archive.snapshot, FILES=FILES)


def registration(root, pilot):
    ticket = json_read(_file(root / "locks/iterative-v4", window.TICKET + ".json"))
    require(digest(ticket) == window.TICKET, "unrecognized training release")
    summary, docs, groups = panel.roster(pilot)
    require(summary == json_read(HERE / "roster.json"), "changed member inventory")
    old = read(HERE.parent / "revision_transfer/evidence/through-8834.json", SHORT)[
        "milestones"
    ][-1]
    long = read(HERE.parent / "window_gain/evidence/windows-8954.json", LONG)
    pins = {}
    for name in analysis.NAMES:
        arm, step = name.split("_")
        if step == "8834":
            info = old["readers"][arm]
            entry, _ = take(root, 8834, arm, ticket, ticket["suffixes"])
        else:
            info = long["readers"][arm]
            entry, _ = window.take(root, arm, 8954, ticket, info["checkpoint"])
        require(info == entry and not info["blocked"], "frozen checkpoint mismatch")
        pins[name] = info["checkpoint"]
    inputs = [
        HERE / k
        for k in (
            "DESIGN.md",
            "roster.json",
            "panel.py",
            "run.py",
            "analysis.py",
            "score.py",
        )
    ]
    inputs.extend(
        Path(k)
        for k in (
            reads.__file__,
            reads.addresses.__code__.co_filename,
            window.__file__,
            fractions.__code__.co_filename,
            archive.__file__,
        )
    )
    header = dict(
        implementation=digest([sha(p) for p in inputs]),
        selector=cued.signature(),
        base=custody.implementation(4),
        version="member-tail-v1",
        split="development",
        device="cpu-bf16",
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        parents=[SHORT, LONG],
        checkpoints=pins,
        inventory=summary,
    )
    return header, docs, groups


def pack(i, x, gate):
    v = x.astype("<f4", copy=False)
    return dict(
        index=i, values=base64.b64encode(v.tobytes()).decode("ascii"), gate=gate
    )


def unpack(i, obj):
    require(
        set(obj) == {"index", "values", "gate"}
        and type(obj["index"]) is int
        and obj["index"] == i
        and len(obj["gate"]) == 8
        and all(type(f) is bool for f in obj["gate"]),
        "member record changed",
    )
    raw = base64.b64decode(obj["values"], validate=True)
    require(len(raw) == 4 * 2 * 256 * 4, "incomplete scores")
    values = np.frombuffer(raw, dtype="<f4").reshape(4, 2, 256).astype(np.float64)
    require(np.isfinite(values).all() and (values >= 0).all(), "invalid scores")
    return values, obj["gate"]


@torch.inference_mode()
def score_model(root, name, cache, header, chain, private, docs):
    arm, stage = name.split("_")
    ckpt = (
        root
        / "results"
        / ("iterative-v4-" + arm.lower() + "-s42")
        / f"step-{int(stage):06d}.pt"
    )
    net, info = load(ckpt, header["checkpoints"][name], 16384)
    require(
        info["cycle"] == 4 and info["step"] == int(stage) and info["arm"] == arm,
        "wrong checkpoint",
    )
    second = view(net)
    start = panel.SIZE * analysis.NAMES.index(name)
    require(start <= len(cache) < start + panel.SIZE, "wrong stream")
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for j in range(len(cache) - start, panel.SIZE):
            x = torch.from_numpy(np.frombuffer(docs[j], dtype="<u4").astype(np.int64))[
                None
            ]
            i = start + j
            row = pack(i, *score.score(net, second, x))
            dest = private / FILES[i + 1]
            custody.emit(dest, row)
            require(row == custody.consume(chain, dest), "damaged private scores")
            cache.append(unpack(i, row))
            print(
                i + 1,
                "scores complete receipt=" + chain.hexdigest(),
                file=sys.stderr,
                flush=True,
            )


def run(root, pilot, private, receipt=None, replay=False):
    header, docs, groups = registration(root, pilot)
    if not replay:
        private.mkdir(mode=0o700, exist_ok=True, parents=True)
        if not (private / "bind.json").exists():
            require(
                not any(private.iterdir())
                and receipt is None
                and not private.is_symlink(),
                "new private directory required",
            )
            custody.emit(private / "bind.json", header)
    records, chain = snapshot(private, receipt, replay)
    require(records[0] == header, "source changed")
    rows = [unpack(i, row) for i, row in enumerate(records[1:])]
    for j, name in enumerate(analysis.NAMES):
        if len(rows) < (j + 1) * panel.SIZE:
            require(not replay, "missing rows")
            score_model(root, name, rows, header, chain, private, docs)
            gc.collect()
    cube = np.stack([v for v, _ in rows]).reshape(3, panel.SIZE, 4, 2, 256)
    flags = np.asarray([g for _, g in rows]).reshape(3, panel.SIZE, 8)
    require((flags == flags[0]).all(), "nonmatching lexical decisions")
    results = analysis.analyze(dict(zip(analysis.NAMES, cube, strict=True)), groups)
    return dict(
        binding=header,
        receipt=chain.hexdigest(),
        redirected=int(flags[0].sum()),
        decisions=panel.SIZE * 8,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for field in ("pilot", "root", "private"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), allow_nan=False, indent=2, sort_keys=True
        )
    )
