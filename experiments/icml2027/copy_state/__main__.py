"""Read two verified training packets. Save only private sufficient statistics."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from bridge_probe import training as bundles
from data import sha
from distant_sums import custody
from distant_sums.reader import load
from remote_cues import intervention

from . import Record, check
from . import extract, training
from .controls import analyze

DIR = Path(__file__).parent
DATA = "236d771931d8373b7331a5e56a59ab2d90bcac4198cd749cc464aa91d1c5d918"
CHECKPOINT = "7dd4373474ce3b02db1b99e88102add2fd51e812f45f2530863c5efa80fb28b5"
RELEASE = "a83bfd5fa60e089a9cf93d0e2c6e603ce17e65c9bc1799eefdde99615ed420cd"
SOURCE = "2cf85a50c0eb0eb5c6977cd177d3eef297823326a5e128c2a089e736453c4b3f"
CASES = tuple(
    (part, index, width)
    for part, width in ((0, 16384), (1, 16384), (1, 4096))
    for index in range(training.SIZES[part])
)
FILES = ["bind.json"] + [f"scores-{i:03d}.json" for i in range(len(CASES))]


def registration():
    paths = (
        DIR / "DESIGN.md",
        DIR / "ROBUSTNESS.md",
        DIR / "__init__.py",
        DIR / "controls.py",
        Path(__file__),
        Path(training.__file__),
        Path(extract.__file__),
        Path(bundles.__file__),
        Path(intervention.__file__),
    )
    return dict(
        version="copy-logit-residual-v1",
        split="training",
        model="F2",
        seed=42,
        step=2048,
        checkpoint=CHECKPOINT,
        source=SOURCE,
        release=RELEASE,
        samples=DATA,
        implementation=hashlib.sha256(
            "".join(sha(p) for p in paths).encode()
        ).hexdigest(),
        reader=custody.implementation(4),
        precision="cpu-bf16",
        torch=str(torch.__version__),
    )


def pack(j, array, discrepancy):
    check(
        array.dtype == np.dtype("<f8") and array.shape == (3, 8, 32),
        "incorrect sufficient statistics",
    )
    return dict(
        ordinal=j,
        error=discrepancy,
        payload=base64.b64encode(array.tobytes()).decode("ascii"),
    )


def unpack(j, item):
    check(
        set(item) == {"ordinal", "error", "payload"}
        and item["ordinal"] == j
        and type(item["ordinal"]) is int
        and type(item["error"]) is float
        and 0 <= item["error"] <= 0.0002,
        "invalid private record",
    )
    raw = base64.b64decode(item["payload"], validate=True)
    check(len(raw) == 3 * 8 * 32 * 8, "short private record")
    x = np.frombuffer(raw, dtype="<f8").reshape(3, 8, 32)
    Record(*x)
    return x, item["error"]


def saved(path, receipt, replay, header):
    check(path.is_dir() and not path.is_symlink(), "bad private path")
    found = {p.name for p in path.glob("*.json")}
    check(
        found == set(FILES[: len(found)]) and 0 < len(found) <= len(FILES),
        "wrong private archive",
    )
    check(not replay or len(found) == len(FILES), "incomplete replay")
    chain = hashlib.sha256()
    check(custody.consume(chain, path / FILES[0]) == header, "configuration mismatch")
    rows = []
    for i, name in enumerate(FILES[1 : len(found)]):
        rows.append(unpack(i, custody.consume(chain, path / name)))
    check(
        (not rows and not replay and receipt is None) or chain.hexdigest() == receipt,
        "missing or wrong score receipt",
    )
    return rows, chain


def group(rows):
    a = np.stack([item[0] for item in rows], axis=1)
    check(a.shape == (3, 512, 8, 32), "shape mismatch")
    return tuple(Record(*a[:, i:j]) for i, j in ((0, 256), (256, 384), (384, 512)))


def reader(root):
    checkpoint = root / "results/iterative-v4-f2-s42/step-002048.pt"
    m, identity = load(checkpoint, CHECKPOINT, 16384)
    check(
        identity["source"] == SOURCE
        and identity["release"] == RELEASE
        and identity["step"] == 2048
        and identity["arm"] == "F2"
        and identity["seed"] == 42
        and identity["cycle"] == 4,
        "unexpected checkpoint",
    )
    return m


def collect(pilot, root, private, receipt=None, replay=False):
    batches, identity = training.sample(pilot)
    check(identity == DATA, "training sample changed")
    header = registration()
    if not replay:
        private.mkdir(exist_ok=True, parents=True, mode=0o700)
        if not (private / FILES[0]).exists():
            check(
                receipt is None
                and not any(private.iterdir())
                and not private.is_symlink(),
                "new output directory required",
            )
            custody.emit(private / FILES[0], header)
    rows, chain = saved(private, receipt, replay, header)
    if len(rows) < len(CASES):
        check(not replay, "missing training rows")
        model = reader(root)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for i in range(len(rows), len(CASES)):
                packet, index, width = CASES[i]
                x = batches[packet][index : index + 1, -width:].astype(np.int64)
                record = pack(i, *extract.extract(model, torch.from_numpy(x)))
                path = private / FILES[i + 1]
                custody.emit(path, record)
                persisted = custody.consume(chain, path)
                check(persisted == record, "failed to persist statistics")
                rows.append(unpack(i, persisted))
                print(
                    i + 1,
                    "scores complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
    return header, chain.hexdigest(), rows


def evaluate(**kwargs):
    header, last, rows = collect(**kwargs)
    return dict(
        binding=header,
        receipt=last,
        records=len(rows),
        max_deployed_absolute_error=max(v for _, v in rows),
        results=analyze(*group(rows)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("pilot", "root", "private"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
