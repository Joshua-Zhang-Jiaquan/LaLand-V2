"""Freeze the two routing decisions and both scorers on the same prefixes."""

from pathlib import Path
import hashlib
import importlib
import json
import os
import stat

import numpy as np
import torch

from chain_dev import generate, language, mix
from content_reader import panel
from data import check, read, sha
from evaluation import development as dev, linked
from ops.controller import save

ROOT = Path(__file__).resolve().parent
KINDS = ("generation", "text")
ROUTES = ("native", "protected")
COUNTS = {"generation": 72, "text": 128}
SIZES = (4096, 16384)
VERSION = "s17-single-read-dev-v2"


def canonical(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def identity(kind, route):
    check(kind in KINDS and route in ROUTES, "not a registered comparison")
    groups = (
        "shared_reader",
        "chain_dev",
        "chain_pointer",
        "chain_transfer",
        "bridge_probe",
        "content_reader",
        "conditional_reader",
        "evaluation",
        "architecture",
        "packed_suffix",
        "suffix_profile",
    )
    files = {}
    for name in groups:
        folder = Path(importlib.import_module(name).__file__).resolve().parent
        check(folder == ROOT.parent / name, "mixed implementation roots")
        for path in sorted(folder.glob("*.py")):
            files[f"{name}/{path.name}"] = sha(path)
    for name in (
        "confirmation_training/binding.py",
        "analysis_dev/conditional_cpu.py",
        "ops/controller.py",
        "ops/__init__.py",
    ):
        files[name] = sha(ROOT.parent / name)
    for name in ("protocol.py", "worker.py"):
        files[f"shared_dev/{name}"] = sha(ROOT / name)
    check(
        files["confirmation_training/binding.py"]
        == "059252014fc81967e9419d16dac4d5e3a86c30950ccdd6c6bc49101072677b5e"
        and files["suffix_profile/capture.py"]
        == "ea094de0ee7e3bb0c53ffbcc8eb40851301070f0b2c22b180673db7c30b98788",
        "unexpected binding or independent scorer",
    )
    check(
        mix.BETA == 0.5
        and mix.ACTIVE == 4
        and language.BATCH == 2
        and language.SIZES == SIZES
        and torch.get_num_threads() == 1,
        "invalid scorer policy",
    )
    return dict(
        version=VERSION,
        kind=kind,
        route=route,
        documents=COUNTS[kind],
        software=digest(files),
        backend=str(torch.__version__),
        numpy=np.__version__,
        protocol=generate.source() if kind == "generation" else language.source(),
        deterministic_order=True,
        split="development",
        device="cpu",
        precision="bf16",
    )


def payload(out, source, *, resume=None):
    """Resume only using the independently logged last completed item digest."""
    check(
        not out.is_symlink()
        and out.resolve() == out
        and out.is_absolute()
        and not out.is_relative_to(ROOT.parents[2]),
        "private output required",
    )
    if resume is None:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        return []
    check(
        out.is_dir()
        and stat.S_IMODE(out.stat().st_mode) == 0o700
        and out.stat().st_uid == os.getuid()
        and not (out / "complete.json").exists(),
        "unsafe or complete output",
    )
    return verify_progress(out, source, resume)


def verify_progress(out, source, pin):
    p = out / "progress.json"
    check(p.is_file() and not p.is_symlink() and sha(p) == pin, "progress receipt mismatch")
    obj = read(p)
    check(
        type(obj) is dict
        and set(obj) == {"source", "rows", "seconds"}
        and obj["source"] == source
        and type(obj["rows"]) is list
        and 0 < len(obj["rows"]) <= COUNTS[source["kind"]]
        and type(obj["seconds"]) is float
        and 0 < obj["seconds"] < 1e9,
        "invalid unfinished result",
    )
    return obj["rows"]


def persist(out, source, rows, seconds):
    check(
        type(seconds) is float and 0 < seconds < 1e9 and 0 < len(rows) <= COUNTS[source["kind"]],
        "invalid progress",
    )
    path = out / "progress.json"
    save(path, dict(rows=rows, source=source, seconds=seconds))
    return sha(path)


def finish(out, source, pin):
    rows = verify_progress(out, source, pin)
    check(
        len(rows) == COUNTS[source["kind"]] and not (out / "complete.json").exists(),
        "incomplete or sealed run",
    )
    p = out / "complete.json"
    save(p, dict(source=source, progress=pin), exclusive=True)
    return sha(p)


def open_packet(out, source, pin):
    p = out / "complete.json"
    check(p.is_file() and not p.is_symlink() and sha(p) == pin, "wrong final digest")
    stamp = read(p)
    check(set(stamp) == {"source", "progress"} and stamp["source"] == source, "source drift")
    rows = verify_progress(out, source, stamp["progress"])
    check(len(rows) == COUNTS[source["kind"]], "missing results")
    return rows, read(out / "progress.json")["seconds"]


def inputs(root, kind):
    """Only existing development loaders. Never enumerate another split."""
    if kind == "generation":
        for info, tokens, annotations in linked.documents(root, 0, 1):
            yield "linked", (info, tokens, annotations)
        docs = dev.panel(root)
        for d in range(2):
            for j in range(20):
                yield "single", (docs[d, j], d, j)
    else:
        check(kind == "text", "unregistered data family")
        docs = language.panel(root)[:, :, :16384]
        for d in range(4):
            for j in range(0, 64, language.BATCH):
                yield "text", (docs[d, j : j + language.BATCH], d, j)


def key(label, inputs):
    if label == "text":
        docs, d, j = inputs
        return dict(domain=d, offset=j, source=dev._digest(docs))
    if label == "linked":
        info, tokens, annotations = inputs
        return dict(source=dev._digest(tokens), document=info, answers=len(annotations))
    check(label == "single", "unexpected packet")
    doc, d, j = inputs
    return panel.inputs(doc, d, j)[0]
