"""Consume one successful endpoint and its own fixed development targets only."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

import boundary_snapshot as boundary
from distant_sums import custody, reader
from evaluation import development as dev
from shared_stages.capture import identity
from wide_language import run as ordinary

from . import (
    ARMS,
    AUDIT,
    CASES,
    HERE,
    PROTOCOL,
    STEP,
    WIDTHS,
    discrepancy,
    fingerprint,
    need,
    snapshot,
    validate,
)
from . import score, stats

FILES = ("bind.json",) + tuple(f"doc-{j:03}.json" for j in range(256))


def bind(root, pilot, arm, pin):
    ref = snapshot(arm, pin)
    expect = identity(arm, STEP, ref)
    need(
        boundary.inspect(root, arm, STEP, expect["checkpoint"]) == ref,
        "unmatched boundary record",
    )
    _, _, report = ordinary.receipt(root, arm, STEP, {(arm, STEP): ref})
    need(
        report["promotion"] is True
        and ordinary.CASES == CASES
        and tuple(dev.DOMAINS) == tuple(stats.DOMAINS)
        and dev.SUFFIX == 256
        and report["span"] == 524288,
        "wrong development report",
    )
    panel = dev.panel(pilot)
    need(
        panel.shape == (4, 64, 16896)
        and panel.dtype == np.dtype("<u4")
        and len(report["rows"]) == 256,
        "changed development roster",
    )
    docs = []
    for i, r in enumerate(report["rows"]):
        d, j = divmod(i, 64)
        x = panel[d, j, :16384]
        need(
            (r["domain"], r["id"], r["span"], r["tokens"])
            == (dev.DOMAINS[d], j, len(x), dev.SUFFIX)
            and r["source"] == dev._digest(x)
            and r["suffix"] == dev._digest(x[-256:]),
            "mismatched ordinary text",
        )
        docs.append(x)
    stamp = fingerprint(
        [
            custody.implementation(4),
            *[
                sha256(Path(f).read_bytes()).hexdigest()
                for f in (
                    HERE / "__init__.py",
                    __file__,
                    score.__file__,
                    stats.__file__,
                    dev.__file__,
                    reader.__file__,
                    identity.__code__.co_filename,
                )
            ],
        ]
    )
    header = dict(
        arm=arm,
        step=STEP,
        checkpoint=expect["checkpoint"],
        boundary=pin,
        cases=CASES,
        source=ref["sidecars"]["development"],
        seed=42,
        precision="cpu-bf16",
        protocol=PROTOCOL,
        torch=str(torch.__version__),
        implementation=stamp,
    )
    return header, expect, docs, report["rows"]


def prefix(folder, header, receipt, replay):
    if not os.path.lexists(folder):
        need(not replay and receipt is None, "missing private archive")
        folder.mkdir(mode=0o700)
        custody.emit(folder / FILES[0], header)
    need(
        folder.resolve(strict=True) == folder
        and folder.is_dir()
        and not folder.stat().st_mode & 0o077,
        "unsafe private location",
    )
    found = sorted(p.name for p in folder.iterdir())
    need(
        found
        and found == list(FILES[: len(found)])
        and (not replay or len(found) == len(FILES)),
        "incomplete or unexpected archive",
    )
    h = sha256()
    known = [custody.consume(h, folder / name) for name in found]
    need(
        known[0] == header
        and (
            (not replay and len(found) == 1 and receipt is None)
            or h.hexdigest() == receipt
        ),
        "archive or witness mismatch",
    )
    return known[1:], h


def row_check(frame, tag, source, audit):
    need(
        set(frame) == {"tag", "audit", "scores"}
        and frame["tag"] == tag
        and frame["audit"] is audit
        and set(frame["scores"]) == set(WIDTHS),
        "changed frame",
    )
    for v in frame["scores"].values():
        need(
            set(v) == set(stats.SCORES)
            and all(type(u) is float and 0 < u < 1e6 for u in v.values())
            and v["live_no_pointer"] == v["state_only_no_pointer"]
            and v["neither_no_pointer"] == v["bias_only_no_pointer"],
            "loss or bias mismatch",
        )
    return dict(domain=source["domain"], id=source["id"], **frame["scores"])


def capture(root, pilot, arm, pin, folder, receipt, replay):
    need(
        torch.get_num_threads() == 1 and os.getenv("CUDA_VISIBLE_DEVICES") == "",
        "offline CPU reader only",
    )
    header, expected, docs, anchors = bind(root, pilot, arm, pin)
    known, h = prefix(folder, header, receipt, replay)
    net = None
    rows = []
    for i, (doc, source) in enumerate(zip(docs, anchors, strict=True)):
        tag = fingerprint([header, source, i])
        audit = i in AUDIT
        if i < len(known):
            frame = known[i]
        else:
            need(not replay, "replay attempted inference")
            if net is None:
                rid = boundary.ident(arm, STEP, header["checkpoint"])
                path = root / "results" / rid / f"step-{STEP:06}.pt"
                net, found = reader.load(path, header["checkpoint"], 16384)
                need(
                    found == expected and not net.training,
                    "reader configuration changed",
                )
            seq = torch.from_numpy(np.array(doc, dtype=np.int64, copy=True))[None, :]
            values = {
                k: score.measure(net, seq[:, -n:], audit=audit)
                for k, n in WIDTHS.items()
            }
            frame = dict(tag=tag, audit=audit, scores=values)
            row_check(frame, tag, source, audit)
            path = folder / FILES[i + 1]
            custody.emit(path, frame)
            need(custody.consume(h, path) == frame, "frame did not persist")
            print(
                i + 1, "verified receipt=" + h.hexdigest(), file=sys.stderr, flush=True
            )
        rows.append(row_check(frame, tag, source, audit))
    result = dict(
        header=header,
        receipt=h.hexdigest(),
        audit=dict(
            documents=len(AUDIT),
            widths=2,
            scores_per_document_and_width=8,
            matched=True,
        ),
        summary=stats.summarize(rows),
        drift=discrepancy(rows, anchors),
    )
    return validate(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "private"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--boundary", required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    report = capture(
        args.root,
        args.pilot,
        args.arm,
        args.boundary,
        args.private,
        args.receipt,
        args.replay,
    )
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
