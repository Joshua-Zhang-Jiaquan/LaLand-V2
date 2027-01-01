"""Secondary development analysis. Require the frozen, complete matched replay first."""

from argparse import ArgumentParser
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from donor_65 import run as parent
from donor_65.members import require, sha
from remote_length import run as source
from scope_pages import pairs
import source_far.observation
from window_gain import digest

from . import observation, stats

HERE = Path(__file__).resolve().parent
DESIGN = "ee2d20f3f3061af7efbdcf323e6177e4c08fbd2e119a4f6dfc723f0eb3491130"
AUDITS = (0, 10)
RECEIPT = dict(direct=True, mutation=True, zero=True, mass=True)


def code():
    files = [Path(__file__), HERE / "__init__.py", Path(pairs.__code__.co_filename)]
    files.extend(
        Path(m.__file__)
        for m in (
            observation,
            stats,
            source,
            parent,
            parent.score,
            parent.members,
            parent.archive,
            parent.custody,
            source_far.observation,
            observation.block,
            observation.archive,
            observation.lexical,
            observation.model,
            source.archive,
            source.archive.prior,
        )
    )
    return digest([source.archive.code(), *[sha(path) for path in files]])


def inputs(root, pilot, private, pins, checkpoint, chain, receipt, expected):
    require(
        sha(HERE / "DESIGN.md") == DESIGN
        and torch.get_num_threads() == 1
        and torch.get_default_device() == torch.device("cpu")
        and source.archive.AUDITS == AUDITS
        and source.LONG == 524288
        and observation.SHORT == 262144
        and observation.GUARD == 4096,
        "unexpected observation settings",
    )
    header, docs, base = source.checked_input(
        root, pilot, private, pins, checkpoint, chain, receipt, expected
    )
    stored, h = parent.snapshot(private, receipt, True)
    require(
        h.hexdigest() == receipt
        and len(stored) == 21
        and digest(header) == digest(stored[0])
        and header["precision"] == "cpu-bf16"
        and header["approval"]["chains"][-1] == chain
        and len(header["approval"]["chains"]) == 6
        and len(docs) == 40
        and all(type(x) is bytes and len(x) == 524288 * 4 for x in docs),
        "wrong endpoint binding",
    )
    rows = [source.archive.prior.decode(i, item) for i, item in enumerate(stored[1:])]
    require(
        np.array_equal(np.concatenate([x[:, [0, 4]] for x, _, _ in rows]), base),
        "different baseline order",
    )
    meta = dict(
        version="remote-association-v1",
        split="development",
        population="constructed",
        step=11778,
        positions=10**10,
        seed=42,
        arm="F2",
        select=False,
        checkpoint=checkpoint,
        chain=chain,
        boundaries=list(pins),
        design=DESIGN,
        native_summary=expected,
        native_archive=receipt,
        source=digest(header),
        code=code(),
        precision=header["precision"],
        reader=header["reader"],
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        histories=sha256(b"".join(docs)).hexdigest(),
        ordered=digest([order for _, _, order in rows]),
    )
    return meta, docs, rows


def decode(record, i):
    require(
        type(record) is dict
        and set(record) == {"pair", "audits", "loss"}
        and type(i) is int
        and type(record["pair"]) is int
        and 0 <= i < 20
        and record["pair"] == i
        and type(record["audits"]) is list
        and len(record["audits"]) == (4 if i in AUDITS else 0)
        and all(
            type(row) is dict
            and row.keys() == RECEIPT.keys()
            and all(v is True for v in row.values())
            for row in record["audits"]
        )
        and type(record["loss"]) is str
        and len(record["loss"]) == 5464,
        "wrong private score record",
    )
    buf = base64.b64decode(record["loss"], validate=True)
    require(
        base64.b64encode(buf).decode() == record["loss"] and len(buf) == 4096,
        "score length",
    )
    arr = np.frombuffer(buf, dtype="<f4")
    require(np.isfinite(arr).all() and arr.min() >= 0, "invalid NLL")
    return arr.reshape(2, 2, 256)


def encode(i, scores, audits):
    require(
        type(scores) is np.ndarray
        and scores.shape == (2, 2, 256)
        and scores.dtype == np.float32,
        "expected factorized FP32 scores",
    )
    raw = scores.astype("<f4", copy=False).tobytes()
    record = dict(pair=i, audits=audits, loss=base64.b64encode(raw).decode())
    require(np.array_equal(scores, decode(record, i)), "codec mismatch")
    return record


def append(root, folder, meta, docs, anchors, saved, h):
    path = root / "results" / "iterative-v4-f2-s42" / "step-011778.pt"
    net, identity = parent.load(path, meta["checkpoint"], 524288)
    require(
        not net.training
        and identity["cycle"] == 4
        and all(
            identity[k] == meta[k]
            for k in ("arm", "step", "seed", "positions", "checkpoint")
        ),
        "wrong trained model",
    )
    for i in range(len(saved), 20):
        values, _, order = anchors[i]
        ids = torch.from_numpy(
            np.stack(
                [np.frombuffer(doc, dtype="<u4") for doc in docs[2 * i : 2 * i + 2]]
            ).astype(np.int64)
        )
        loss, checks = observation.measure(net, ids, values, order, audit=i in AUDITS)
        record = encode(i, loss, checks)
        path = folder / parent.FILES[i + 1]
        parent.custody.emit(path, record)
        back = parent.custody.consume(h, path)
        require(back == record, "record changed")
        saved.append(decode(back, i))
        print(
            f"{i+1} pairs complete receipt={h.hexdigest()}", file=sys.stderr, flush=True
        )


def joint(anchors, saved):
    require(len(anchors) == len(saved) == 20, "incomplete reciprocal pairs")
    native = np.stack([arr for arr, _, _ in anchors])
    flat = np.stack(saved)
    require(
        native.shape == (20, 2, 18, 256)
        and flat.shape == (20, 2, 2, 256)
        and flat.dtype == native.dtype == np.float32
        and np.array_equal(native[:, :, 10], native[:, :, 17]),
        "inconsistent matched inputs",
    )
    scores = np.concatenate([native[:, :, [9, 16]], flat, native[:, :, 1:2]], axis=2)
    return stats.slot_report(scores)


def run(*, rows, resume=None, replay=False, **kwargs):
    require(
        type(replay) is bool
        and rows.is_absolute()
        and rows.resolve() == rows
        and not any(
            rows.is_relative_to(q.resolve()) or q.resolve().is_relative_to(rows)
            for q in (
                HERE.parents[2],
                kwargs["root"],
                kwargs["pilot"],
                kwargs["private"],
            )
        ),
        "use separate private output",
    )
    meta, docs, anchors = inputs(**kwargs)
    if not replay:
        rows.mkdir(mode=0o700, exist_ok=True)
    require(
        rows.is_dir() and not rows.is_symlink() and not rows.stat().st_mode & 0o077,
        "expected private archive",
    )
    binding = rows / parent.FILES[0]
    if not replay and not binding.exists():
        require(resume is None and not any(rows.iterdir()), "fresh output required")
        parent.custody.emit(binding, meta)
    stored, h = parent.snapshot(rows, resume, replay)
    require(digest(stored[0]) == digest(meta), "changed association binding")
    saved = [decode(r, i) for i, r in enumerate(stored[1:])]
    if len(saved) < 20:
        require(not replay, "incomplete replay")
        append(kwargs["root"], rows, meta, docs, anchors, saved, h)
    return dict(
        binding=meta,
        archive=h.hexdigest(),
        intact_and_exchange=80,
        direct=8,
        mutated=8,
        results=joint(anchors, saved),
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "private", "rows"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pins", nargs=2, required=True)
    for k in ("checkpoint", "chain", "receipt", "expected"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--resume")
    p.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
