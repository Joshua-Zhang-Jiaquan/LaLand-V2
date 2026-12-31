"""Recompute native 16K and 65K, then perturb only history preceding the last 16K."""

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from donor_65 import score as original
from donor_65.members import read, require, sha
from source_65 import run as primary
from source_65 import inputs
from window_gain import digest

from . import observation
from . import analysis, summarize, N

HERE = Path(__file__).parent
SHORT = 16384
REMOTE = 65536 - SHORT
FILES = ["bind.json"] + [f"pair-{k:02d}.json" for k in range(N // 2)]
snapshot = bind(primary.parent.archive.snapshot, FILES=FILES)
custody = primary.parent.custody


def attach(root, pilot, step, profile, records, report, expected):
    locked = read(report, expected)
    header = locked["binding"]
    require(
        step in (8954, 10882)
        and step == header["step"]
        and header["split"] == "training"
        and step < header["not_before"] == 10883,
        "post-exposure or different source panel",
    )
    replay, scores, labels = primary.recover(
        root,
        pilot,
        records,
        step,
        profile,
        header["profile"],
        receipt=locked["receipt"],
        replay=True,
    )
    require(replay == locked, "primary replay mismatch")
    meta, docs, repeats = inputs.select(pilot)
    require(
        meta == read(primary.HERE / "inputs.json", primary.INPUTS) and len(docs) == N,
        "source drift",
    )
    binding = dict(
        version="isolated-16k-swap-v1",
        split="training",
        step=step,
        seed=42,
        study=expected,
        checkpoint=header["checkpoints"]["F2"],
        inputs=primary.INPUTS,
        receipts=locked["receipt"],
        retained=SHORT,
        paired=N // 2,
        source=digest(
            [
                sha(Path(x))
                for x in (
                    __file__,
                    HERE / "DESIGN.md",
                    HERE / "FEEDBACK.md",
                    HERE / "BOUNDARY.md",
                    observation.__file__,
                    HERE / "__init__.py",
                    primary.__file__,
                    original.__file__,
                    analysis.__file__,
                    bind.__code__.co_filename,
                )
            ]
        ),
    )
    return binding, docs, labels, repeats, scores["F2"]


def encode(j, x, flags):
    require(flags.shape == (2, 3, 8) and flags.dtype == np.bool_, "bad boundary input")
    require(x.dtype == np.float32 and x.shape == (2, 26, 256), "unexpected score form")
    return dict(
        index=j,
        flags=flags.tolist(),
        loss=base64.b64encode(x.astype("<f4", copy=False).tobytes()).decode("ascii"),
    )


def decode(j, record, prior):
    require(
        set(record) == {"index", "loss", "flags"}
        and type(record["index"]) is int
        and record["index"] == j
        and type(j) is int
        and 0 <= j < N // 2,
        "reordered observations",
    )
    raw = np.frombuffer(
        base64.b64decode(record["loss"], validate=True), dtype="<f4"
    ).reshape(2, 26, 256)
    require(np.isfinite(raw).all() and (raw >= 0).all(), "invalid target losses")
    # Check all 16K native slots and both full-width native paths against the first study.
    reference = prior[2 * j : 2 * j + 2]
    require(
        np.array_equal(raw[:, :2], reference[:, 1])
        and np.array_equal(raw[:, 3:5], reference[:, 2]),
        "native input, addresses or losses changed",
    )
    flags = np.asarray(record["flags"])
    require(flags.shape == (2, 3, 8) and flags.dtype == np.bool_, "invalid flags")
    return raw.astype(np.float64), flags


def run(
    root,
    pilot,
    step,
    profile,
    records,
    report,
    expected,
    private,
    receipt=None,
    replay=False,
):
    header, docs, labels, repeats, prior = attach(
        root, pilot, step, profile, records, report, expected
    )
    if not replay:
        private.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not (private / "bind.json").exists():
            require(
                not private.is_symlink()
                and not any(private.iterdir())
                and receipt is None,
                "private directory must start empty",
            )
            custody.emit(private / "bind.json", header)
    cached, chain = snapshot(private, receipt, replay)
    require(header == cached[0], "changed frozen design")
    rows = [decode(j, item, prior) for j, item in enumerate(cached[1:])]
    if len(rows) < N // 2:
        require(not replay, "incomplete archival proof")
        file = root / "results/iterative-v4-f2-s42" / f"step-{step:06d}.pt"
        model, model_id = primary.parent.load(file, header["checkpoint"], 65536)
        require(
            model_id["arm"] == "F2"
            and model_id["cycle"] == 4
            and model_id["seed"] == 42
            and model_id["step"] == step
            and not model.cfg.hierarchy,
            "unexpected reader",
        )
        checks = set(np.cumsum([0, *analysis.SIZES[:-1]]) // 2)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for j in range(len(rows), N // 2):
                x = torch.from_numpy(
                    np.stack(
                        [
                            np.frombuffer(doc, dtype="<u4")
                            for doc in docs[2 * j : 2 * j + 2]
                        ]
                    ).astype(np.int64)
                )
                block = encode(j, *observation.measure(model, x, audit=j in checks))
                payload = decode(j, block, prior)
                path = private / FILES[j + 1]
                custody.emit(path, block)
                require(block == custody.consume(chain, path), "corrupt output")
                rows.append(payload)
                print(
                    j + 1,
                    "pairs complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
    raw, flags = [np.concatenate(x) for x in zip(*rows, strict=True)]
    summary = dict(
        binding=header,
        receipt=chain.hexdigest(),
        results=summarize(raw, flags, labels, repeats),
    )
    return summary, raw, flags, labels, repeats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "profile", "records", "report", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--step", type=int, choices=(8954, 10882), required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args()))[0],
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )
