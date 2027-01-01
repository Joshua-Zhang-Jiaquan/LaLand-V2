"""Verify the final archive, add only local CPU scores and compare scoped indices."""

from argparse import ArgumentParser
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

import boundary_snapshot as boundary
from confirmation_training import binding
from donor_65 import run as parent
from donor_65.members import read, require, sha
from remote_length import run as source
import short_reader_262
from short_reader_262 import index as old, neural
from suffix_cache import engine, index, oracle
from window_gain import cases, digest
from within_width.analysis import _validate_scores

from . import (
    BUFFER,
    CUT,
    DESIGN,
    HERE,
    LOCAL,
    LONG,
    PAIRS,
    SAMPLES,
    SCORED,
    STEP,
    analyze,
    assemble,
    local,
)

AUDIT = (0, 10)


def code():
    files = [
        HERE / "__init__.py",
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (
                local,
                source,
                binding,
                parent,
                parent.archive,
                parent.score,
                parent.custody,
                short_reader_262,
                old,
                neural,
                neural.observation,
                index,
                engine,
                oracle,
                boundary,
            )
        ],
        Path(_validate_scores.__code__.co_filename),
        Path(cases.__code__.co_filename),
    ]
    return digest([sha(p) for p in files])


def _anchors(root, header, pin):
    folder = root / "results" / "iterative-v4-f2-s42"
    public = read(boundary.HERE / "evidence" / "F2-11778.json", pin)
    anchor = header["approval"]["stages"]["11778"]
    require(
        public["checkpoint"] == header["checkpoint"]
        and public["reported_gate"] is True
        and public["width"] == LONG
        and anchor["boundary"] == pin
        and public["bytes"]
        == boundary.verify_payload(folder / "step-011778.pt", header["checkpoint"]),
        "wrong final evidence",
    )
    packet = read(folder / "dev-11778.json", public["sidecars"]["development"])
    _validate_scores(packet, public)
    panel = packet["constructed"]
    require(
        cases(panel, "constructed", LONG) == anchor["cases"], "different case order"
    )
    refs = np.array(
        [[v[k]["nll"] for k in ("short", "long")] for v in panel], dtype=np.float64
    )
    require(
        refs.shape == (SAMPLES, 2) and np.isfinite(refs).all() and refs.min() >= 0,
        "wrong development scores",
    )
    return refs


def inputs(root, pilot, private, pins, checkpoint, chain, receipt, expected):
    require(
        sha(HERE / "DESIGN.md") == DESIGN
        and torch.get_num_threads() == 1
        and torch.get_default_device().type == "cpu"
        and source.archive.AUDITS == AUDIT,
        "wrong protocol",
    )
    header, docs, replay = source.checked_input(
        root, pilot, private, pins, checkpoint, chain, receipt, expected
    )
    require(
        len(docs) == SAMPLES
        and all(type(x) is bytes and len(x) == LONG * 4 for x in docs)
        and header["precision"] == "cpu-bf16"
        and header["approval"]["chains"][-1] == chain
        and len(header["approval"]["chains"]) == 6,
        "wrong development replay",
    )
    anchors = _anchors(root, header, pins[1])
    meta = dict(
        version="short-endpoint-v1",
        design=DESIGN,
        code=code(),
        step=STEP,
        seed=42,
        arm="F2",
        split="development",
        population="constructed",
        select=False,
        positions=10**10,
        checkpoint=checkpoint,
        boundaries=list(pins),
        chain=chain,
        evidence=expected,
        receipt=receipt,
        source=digest(header),
        precision=header["precision"],
        reader=header["reader"],
        geometry=dict(
            width=LONG,
            local=LOCAL,
            buffer=BUFFER,
            exchange=CUT,
            targets=SCORED,
            minimum_distance=LONG - SCORED - CUT + 1,
        ),
        docs=sha256(b"".join(docs)).hexdigest(),
        anchors=digest(anchors.tolist()),
        numpy=str(np.__version__),
        torch=str(torch.__version__),
    )
    return meta, [np.frombuffer(x, dtype="<u4") for x in docs], replay, anchors


def decode(record, i):
    require(
        type(i) is int
        and 0 <= i < PAIRS
        and type(record) is dict
        and set(record) == {"pair", "audits", "local"}
        and type(record["pair"]) is int
        and record["pair"] == i
        and type(record["audits"]) is int
        and record["audits"] == (2 if i in AUDIT else 0)
        and type(record["local"]) is str,
        "invalid local score record",
    )
    raw = base64.b64decode(record["local"], validate=True)
    require(len(raw) == 2 * SCORED * 4, "wrong score count")
    scores = np.frombuffer(raw, dtype="<f4").reshape(2, SCORED)
    require(np.isfinite(scores).all() and scores.min() >= 0, "bad local loss")
    return scores


def encode(a, i):
    require(
        type(a) is np.ndarray and a.shape == (2, SCORED) and a.dtype == np.float32,
        "two FP32 trajectories required",
    )
    encoded = base64.b64encode(a.astype("<f4", copy=False).tobytes()).decode("ascii")
    record = dict(pair=i, audits=2 if i in AUDIT else 0, local=encoded)
    require(np.array_equal(decode(record, i), a), "score round trip")
    return record


def capture(root, panel, meta, rows, saved, h):
    path = root / "results" / "iterative-v4-f2-s42" / "step-011778.pt"
    net, identity = parent.load(path, meta["checkpoint"], LONG)
    require(
        not net.training
        and identity["cycle"] == 4
        and all(
            identity[key] == meta[key]
            for key in ("checkpoint", "positions", "seed", "arm", "step")
        ),
        "different reader",
    )
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        for i in range(len(saved), PAIRS):
            values = np.stack(
                [
                    local.measure(net, panel[j], audit=i in AUDIT)
                    for j in (2 * i, 2 * i + 1)
                ]
            )
            rec = encode(values, i)
            file = rows / parent.FILES[i + 1]
            parent.custody.emit(file, rec)
            back = parent.custody.consume(h, file)
            require(rec == back, "changed local measurement")
            saved.append(decode(back, i))
            print(
                f"{i+1} pairs complete receipt={h.hexdigest()}",
                file=sys.stderr,
                flush=True,
            )


def run(*, rows, resume=None, replay=False, **kwargs):
    require(
        type(replay) is bool
        and rows.is_absolute()
        and rows.resolve() == rows
        and not any(
            rows.is_relative_to(p.resolve()) or p.resolve().is_relative_to(rows)
            for p in (
                HERE.parents[2],
                kwargs["private"],
                kwargs["pilot"],
                kwargs["root"],
            )
        ),
        "use a separate private archive",
    )
    meta, panel, previous, anchors = inputs(**kwargs)
    if not replay:
        rows.mkdir(mode=0o700, exist_ok=True)
    require(
        rows.is_dir() and not rows.is_symlink() and not rows.stat().st_mode & 0o077,
        "expected a private output directory",
    )
    first = rows / parent.FILES[0]
    if not replay and not first.exists():
        require(resume is None and not any(rows.iterdir()), "empty archive required")
        parent.custody.emit(first, meta)
    stored, h = parent.snapshot(rows, resume, replay)
    require(digest(stored[0]) == digest(meta), "changed local replay binding")
    saved = [decode(rec, i) for i, rec in enumerate(stored[1:])]
    if len(saved) < PAIRS:
        require(not replay, "incomplete replay")
        capture(kwargs["root"], panel, meta, rows, saved, h)
    require(len(saved) == PAIRS, "incomplete pairs")
    bases = assemble(np.concatenate(saved), previous)
    return dict(
        **meta,
        archive=h.hexdigest(),
        pairs=PAIRS,
        local_mutations=4,
        targets=SAMPLES * SCORED,
        results=analyze(panel, bases, anchors),
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    for arg in ("root", "pilot", "private", "rows"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--pins", nargs=2, required=True)
    for arg in ("checkpoint", "chain", "receipt", "expected"):
        p.add_argument("--" + arg, required=True)
    p.add_argument("--resume")
    p.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
