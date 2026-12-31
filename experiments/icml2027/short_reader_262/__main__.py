"""Private, resumable CPU scoring of the approved 262K constructed development panel."""

from argparse import ArgumentParser
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from donor_65 import run as old
from donor_65.members import sha
from suffix_cache import engine, oracle
from window_gain import digest
from . import (
    HERE,
    STEP,
    WIDTH,
    SHORT,
    TARGETS,
    PAIRS,
    DESIGN,
    check_counts,
    require,
    report,
    neural,
    index,
)

FILES = ["bind.json"] + [f"pair-{i:02d}.json" for i in range(PAIRS)]
snapshot = bind(old.archive.snapshot, FILES=FILES)


def code():
    sources = [
        sha(HERE / name)
        for name in ("__init__.py", "__main__.py", "neural.py", "index.py")
    ]
    deps = (engine, oracle, old.custody, old.members, old.score, old.archive)
    return digest(
        [
            *sources,
            *[sha(Path(m.__file__)) for m in deps],
            old.custody.implementation(4),
        ]
    )


def decode(row, pair):
    require(
        set(row) == {"pair", "loss", "mutations"}
        and type(row["pair"]) is int
        and row["pair"] == pair
        and type(row["mutations"]) is int
        and row["mutations"] == (4 if pair in (0, 10) else 0)
        and type(row["loss"]) is str,
        "wrong pair or audit",
    )
    raw = base64.b64decode(row["loss"], validate=True)
    require(len(raw) == 2 * 2 * TARGETS * 4, "wrong score length")
    v = np.frombuffer(raw, dtype="<f4").reshape(2, 2, TARGETS)
    require(np.isfinite(v).all() and v.min() >= 0, "bad likelihood")
    return v


def encode(pair, values):
    require(
        type(pair) is int
        and 0 <= pair < PAIRS
        and type(values) is np.ndarray
        and values.shape == (2, 2, TARGETS)
        and values.dtype == np.float32,
        "wrong score tensor",
    )
    blob = base64.b64encode(values.astype("<f4", copy=False).tobytes()).decode("ascii")
    record = dict(pair=pair, loss=blob, mutations=4 if pair in (0, 10) else 0)
    require(np.array_equal(decode(record, pair), values), "failed typed roundtrip")
    return record


def sparse(panel, base):
    scores = []
    counts = []
    for i, x in enumerate(panel):
        z, c = index.one(x, panel[i ^ 1], base[i])
        require(
            type(z) is np.ndarray
            and z.shape == (2, 5, TARGETS)
            and z.dtype == np.float64
            and np.array_equal(z[:, 0], base[i]),
            "neural base changed",
        )
        check_counts(c)
        scores.append(z)
        counts.append(c)
    return np.stack(scores), counts


def validate(root, pilot, boundary, chain):
    require(
        sha(HERE / "DESIGN.md") == DESIGN
        and torch.get_num_threads() == 1
        and torch.get_default_device().type == "cpu",
        "wrong design or device",
    )
    header, docs, anchors = neural.inputs(root, pilot, boundary, chain)
    require(
        header["chain"] == chain
        and header["boundary"] == boundary
        and header["identity"]["checkpoint"] == header["checkpoint"]
        and header["identity"]["step"] == STEP
        and header["identity"]["arm"] == "F2"
        and header["identity"]["cycle"] == 4
        and header["identity"]["seed"] == 42
        and all(
            old.custody.valid_pin(header[k])
            for k in ("primary", "extra", "boundary", "chain", "checkpoint")
        )
        and len(docs) == 2 * PAIRS
        and all(type(x) is bytes and len(x) == 4 * WIDTH for x in docs)
        and type(anchors) is np.ndarray
        and anchors.shape == (40, 2)
        and anchors.dtype == np.float64
        and np.isfinite(anchors).all()
        and anchors.min() >= 0,
        "different scoring panel",
    )
    meta = dict(
        version="short-reader-262-v1",
        split="development",
        population="constructed",
        step=STEP,
        arm="F2",
        seed=42,
        width=WIDTH,
        short=SHORT,
        positions=header["identity"]["positions"],
        design=DESIGN,
        code=code(),
        reader=header["checkpoint"],
        boundary=boundary,
        chain=chain,
        primary=header["primary"],
        extra=header["extra"],
        inputs=digest(header),
        docs=sha256(b"".join(docs)).hexdigest(),
        anchors=digest(anchors.tolist()),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        select=False,
    )
    return (
        meta,
        [np.frombuffer(x, dtype="<u4") for x in docs],
        anchors,
        header["identity"],
    )


def run(root, pilot, boundary, chain, private, receipt=None, replay=False):
    require(
        private.is_absolute()
        and private.resolve() == private
        and not private.is_relative_to(HERE.parents[2])
        and not private.is_relative_to(root.resolve())
        and not private.is_relative_to(pilot.resolve()),
        "private output path",
    )
    meta, panel, anchors, identity = validate(root, pilot, boundary, chain)
    if not replay:
        private.mkdir(mode=0o700, exist_ok=True)
    require(
        private.is_dir()
        and not private.is_symlink()
        and not (private.stat().st_mode & 0o077),
        "private output permissions",
    )
    if not replay and not (private / FILES[0]).exists():
        require(
            receipt is None and not any(private.iterdir()),
            "new private archive required",
        )
        old.custody.emit(private / FILES[0], meta)
    records, h = snapshot(private, receipt, replay)
    require(digest(records[0]) == digest(meta), "changed inputs or code")
    pairs = [decode(row, i) for i, row in enumerate(records[1:])]
    if len(pairs) < PAIRS:
        require(not replay, "unsealed capture")
        folder = root / "results" / "iterative-v4-f2-s42"
        net, observed = old.load(folder / f"step-{STEP:06d}.pt", meta["reader"], WIDTH)
        require(observed == identity and not net.training, "wrong weights")
        with (
            torch.inference_mode(),
            torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        ):
            for i in range(len(pairs), PAIRS):
                values = np.stack(
                    [
                        neural.measure(net, panel[j], audit=i in (0, 10))
                        for j in (2 * i, 2 * i + 1)
                    ]
                )
                record = encode(i, values)
                dst = private / FILES[i + 1]
                old.custody.emit(dst, record)
                reread = old.custody.consume(h, dst)
                require(reread == record, "score storage")
                pairs.append(decode(reread, i))
                print(
                    f"{i+1} pairs complete receipt={h.hexdigest()}",
                    file=sys.stderr,
                    flush=True,
                )
        del net
    base = np.concatenate(pairs, axis=0)
    require(base.shape == (40, 2, TARGETS) and len(pairs) == PAIRS, "incomplete panel")
    scores, counts = sparse(panel, base)
    return dict(
        **meta,
        archive=h.hexdigest(),
        pairs=PAIRS,
        targets=40 * TARGETS,
        mutations=8,
        results=report(scores, counts, anchors),
    )


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "private"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--boundary", required=True)
    cli.add_argument("--chain", required=True)
    cli.add_argument("--receipt")
    cli.add_argument("--replay", action="store_true")
    print(
        json.dumps(
            run(**vars(cli.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
