"""Authenticated and resumable reciprocal-prefix development intervention."""

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
from data import Bundle
from distant_sums import custody
from distant_sums.reader import load
from evaluation import development as dev
from remote_cues import __main__ as archive, intervention
from window_gain import __main__ as window, cases, digest, fractions

from . import members, score, aggregate
from .members import require, sha, read, CROP, TARGET

DIR = Path(__file__).parent
FILES = ["bind.json"] + [f"pair-{i:02d}.json" for i in range(20)]
PARENT = "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98"
BASE = DIR.parent / "window_gain/evidence/windows-8954.json"
snapshot = bind(archive.snapshot, FILES=FILES)


def inventory(root, pilot):
    prior = read(BASE, PARENT)
    from data import read as data_read
    from evaluation.long_context import digest as commitment
    from cycle_four_audit.gates import _file

    ticket = data_read(_file(root / "locks/iterative-v4", window.TICKET + ".json"))
    require(commitment(ticket) == window.TICKET, "wrong ticket")
    pin = prior["readers"]["F2"]["checkpoint"]
    info, report = window.take(root, "F2", 8954, ticket, pin)
    require(
        info == prior["readers"]["F2"]
        and not info["blocked"]
        and cases(report["constructed"], "constructed", CROP)
        == prior["results"]["constructed"]["cases"],
        "wrong parent scores",
    )
    _, _, indices, labels = members.inventory(pilot)
    require(
        members.summary(pilot) == json.loads((DIR / "coverage.json").read_bytes()),
        "changed membership",
    )
    packet = Bundle(pilot / "long-dev")
    lengths = dev.byte_lengths(pilot.parent / "hl-next16/raw/tokenizer.json")
    docs, classes, reference = [], [], []
    for i, idx in enumerate(indices[0] + indices[1]):
        row = report["constructed"][i]
        doc = packet.x[idx, -CROP:]
        require(
            row["source"] == dev._digest(doc)
            and row["suffix"] == dev._digest(doc[-TARGET:])
            and row["bytes"] == dev.byte_count(doc[-TARGET:], lengths)
            and doc.max() < 248070,
            "unmatched target or input",
        )
        docs.append(doc)
        classes.append(labels[idx])
        reference.append([row[k]["nll"] for k in ("short", "long")])
    path = root / "results/iterative-v4-f2-s42/step-008954.pt"
    return docs, classes, np.asarray(reference, dtype=np.float64), path, pin


def registration(pin):
    files = [
        DIR / x
        for x in (
            "DESIGN.md",
            "members.py",
            "score.py",
            "aggregate.py",
            "coverage.json",
            "run.py",
        )
    ]
    files.extend(
        Path(path)
        for path in (
            archive.__file__,
            intervention.__file__,
            window.__file__,
            fractions.__code__.co_filename,
            score.addresses.__code__.co_filename,
        )
    )
    return dict(
        version="prefix-identity-65k-v1",
        parent=PARENT,
        checkpoint=pin,
        model="F2",
        step=8954,
        seed=42,
        source=digest([sha(p) for p in files]),
        reader=custody.implementation(4),
        precision="cpu-bf16",
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        split="development",
        release=members.RELEASE,
    )


def pack(i, records):
    require(len(records) == 2, "wrong pair size")
    losses = np.stack([x for x, _ in records]).astype("<f4", copy=False)
    flags = np.stack([y for _, y in records])
    require(
        flags.dtype == np.bool_
        and flags.shape == (2, 5, 8)
        and losses.shape == (2, 13, 256),
        "bad pair results",
    )
    return dict(
        ordinal=i,
        payload=base64.b64encode(losses.tobytes()).decode("ascii"),
        flags=flags.tolist(),
    )


def unpack(i, stored):
    require(
        set(stored) == {"ordinal", "payload", "flags"}
        and type(stored["ordinal"]) is int
        and stored["ordinal"] == i,
        "wrong pair order",
    )
    values = np.frombuffer(
        base64.b64decode(stored["payload"], validate=True), dtype="<f4"
    )
    flags = np.asarray(stored["flags"])
    require(
        values.size == 2 * 13 * 256
        and flags.dtype == np.bool_
        and flags.shape == (2, 5, 8)
        and np.isfinite(values).all()
        and (values >= 0).all(),
        "bad archived panel",
    )
    return values.reshape(2, 13, 256).astype(np.float64), flags


def run(root, pilot, private, receipt=None, replay=False):
    docs, labels, reference, path, pin = inventory(root, pilot)
    header = registration(pin)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / FILES[0]).exists():
            require(
                not any(private.iterdir())
                and receipt is None
                and not private.is_symlink(),
                "need a new private directory",
            )
            custody.emit(private / FILES[0], header)
    cache, chain = snapshot(private, receipt, replay)
    require(cache[0] == header, "different code, source or model")
    data = [unpack(i, row) for i, row in enumerate(cache[1:])]
    if len(data) < 20:
        require(not replay, "short private panel")
        model, identity = load(path, pin, CROP)
        require(
            identity["cycle"] == 4
            and identity["step"] == 8954
            and identity["arm"] == "F2",
            "wrong checkpoint",
        )
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for i in range(len(data), 20):
                x = torch.from_numpy(np.stack(docs[2 * i : 2 * i + 2]).astype(np.int64))
                row = pack(i, score.score(model, x, audit=i in (0, 10)))
                dest = private / FILES[i + 1]
                custody.emit(dest, row)
                require(custody.consume(chain, dest) == row, "saved receipt changed")
                data.append(unpack(i, row))
                print(
                    i + 1,
                    "pairs complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
    losses, flags = (np.concatenate(vals, axis=0) for vals in zip(*data, strict=True))
    return dict(
        binding=header,
        receipt=chain.hexdigest(),
        results=aggregate.analyze(losses, flags, labels, reference),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "private"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, allow_nan=False, indent=2
        )
    )
