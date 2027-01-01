"""Capture F1 or H1 and optionally join with the complete two-query archive."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

import boundary_snapshot as boundaries
from distant_sums import custody, reader
from endpoint_correction import capture as correction, discrepancy, validate
from evaluation import development as dev
from shared_stages.capture import identity
from wide_language import run as ordinary

from . import (AUDIT, CASES, DESIGN, HERE, PAIRS, STEP, WIDTHS, boundary,
               fetch, fingerprint, first_row, merge, need)
from . import score, stats


def prepare(root, pilot, arm, pin):
    ref = boundary(arm, pin)
    expected = identity(arm, STEP, ref)
    need(boundaries.inspect(root, arm, STEP, expected["checkpoint"]) == ref,
         "single-read boundary changed")
    _, _, report = ordinary.receipt(root, arm, STEP, {(arm, STEP): ref})
    panel = dev.panel(pilot)
    need(
        report["promotion"] is True and report["span"] == 524288
        and ordinary.CASES == CASES and len(report["rows"]) == 256
        and tuple(dev.DOMAINS) == ("english", "chinese", "math", "qa") and dev.SUFFIX == 256
        and panel.shape == (4, 64, 16896) and panel.dtype == np.dtype("<u4"),
        "different development panel",
    )
    docs = []
    for i, row in enumerate(report["rows"]):
        d, j = divmod(i, 64)
        x = panel[d, j, :16384]
        need(
            (row["domain"], row["id"], row["span"], row["tokens"])
            == (dev.DOMAINS[d], j, len(x), dev.SUFFIX)
            and row["source"] == dev._digest(x) and row["suffix"] == dev._digest(x[-256:]),
            "different source, target or order",
        )
        docs.append(x)
    code = [HERE / "__init__.py", __file__, score.__file__, stats.__file__,
            correction.__file__, dev.__file__, reader.__file__, identity.__code__.co_filename]
    header = dict(
        arm=arm, step=STEP, boundary=pin, checkpoint=ref["checkpoint"], source=ref["sidecars"]["development"],
        cases=CASES, seed=42, precision="cpu-bf16", design=DESIGN, torch=str(torch.__version__),
        implementation=fingerprint([custody.implementation(4),
                                    *[sha256(Path(f).read_bytes()).hexdigest() for f in code]]),
    )
    return header, expected, docs, report["rows"]


def _load(root, expected):
    rid = boundaries.ident(expected["arm"], STEP, expected["checkpoint"])
    net, found = reader.load(root / "results" / rid / f"step-{STEP:06}.pt",
                             expected["checkpoint"], 16384)
    need(found == expected and not net.training, "wrong reader")
    return net


def _inputs(doc):
    return torch.from_numpy(np.array(doc, dtype=np.int64, copy=True))[None, :]


def collect(root, folder, header, expected, docs, anchors, *, receipt, replay):
    known, digest = correction.prefix(folder, header, receipt, replay)
    net, rows = None, []
    for i, (doc, anchor) in enumerate(zip(docs, anchors, strict=True)):
        if i < len(known):
            frame = known[i]
        else:
            need(not replay, "capture forbidden during replay")
            if net is None:
                net = _load(root, expected)
            seq = _inputs(doc)
            value = {k: score.measure(net, seq[:, -n:], audit=i in AUDIT) for k, n in WIDTHS.items()}
            frame = dict(tag=fingerprint([header, anchor, i]), scores=value, audit=i in AUDIT)
            first_row(frame, header, anchor, i)
            dest = folder / correction.FILES[i + 1]
            custody.emit(dest, frame)
            need(custody.consume(digest, dest) == frame, "incomplete write")
            print(i + 1, "verified receipt=" + digest.hexdigest(), file=sys.stderr, flush=True)
        rows.append(first_row(frame, header, anchor, i))
    return rows, digest.hexdigest()


def _pair(root, pilot, secondary, pin, one, header, docs, anchors):
    two = PAIRS[header["arm"]]
    prior = validate(fetch(correction.HERE / "evidence" / f"{two}.json", pin))
    other = prior["header"]
    need(other["arm"] == two and other["torch"] == header["torch"]
         and other["cases"] == header["cases"] and other["checkpoint"] != header["checkpoint"],
         "different precision, panel or arm")
    # Rebuild all public scores and commitments from the existing private records.
    result = correction.capture(root, pilot, two, other["boundary"], secondary,
                                prior["receipt"], True)
    need(fingerprint(result) == fingerprint(prior), "different paired intervention")
    h2, expected, other_docs, refs = correction.bind(root, pilot, two, other["boundary"])
    need(h2 == other, "different intervention binding")
    frames, _ = correction.prefix(secondary, h2, prior["receipt"], True)
    paired = []
    for i, (a, b, doc, alt, frame) in enumerate(zip(anchors, refs, docs, other_docs, frames, strict=True)):
        need(np.array_equal(doc, alt) and all(
            a[k] == b[k] for k in ("domain", "id", "source", "suffix", "span", "tokens", "bytes")
        ), "unmatched document")
        paired.append(correction.row_check(frame, fingerprint([h2, b, i]), b, i in AUDIT))
    # Only audit documents re-evaluate the native one-query program with paired weights.
    converted = score.as_single(_load(root, expected))
    for i in AUDIT:
        seq = _inputs(docs[i])
        for k, n in WIDTHS.items():
            values = score.measure(converted, seq[:, -n:])
            reference = paired[i][k]
            need(values == dict(one=reference["neither"],
                                one_no_pointer=reference["neither_no_pointer"]),
                 "native one-query execution differs from feedback removal")
    return dict(other_arm=two, other_aggregate=pin, other_header=h2,
                other_receipt=prior["receipt"], conversion_checks=len(AUDIT)*2*len(WIDTHS),
                estimates=stats.compare(merge(one, paired)))


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "private"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--arm", required=True, choices=tuple(PAIRS))
    p.add_argument("--boundary", required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--secondary", type=Path)
    p.add_argument("--aggregate")
    a = p.parse_args()
    need(torch.get_num_threads() == 1 and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
         and ((a.secondary is None) == (a.aggregate is None))
         and (a.secondary is None or (a.replay and a.receipt)), "invalid invocation")
    header, expected, docs, anchors = prepare(a.root, a.pilot, a.arm, a.boundary)
    one, receipt = collect(a.root, a.private, header, expected, docs, anchors,
                           receipt=a.receipt, replay=a.replay)
    drift = discrepancy([{k: dict(live=r[k]["one"]) for k in WIDTHS} for r in one], anchors)
    result = dict(version="one-read-at-10b-v1", split="development", exploratory=True,
                  header=header, receipt=receipt, native_audits=len(AUDIT)*len(WIDTHS), drift=drift)
    if a.secondary:
        result.update(_pair(a.root, a.pilot, a.secondary, a.aggregate, one, header, docs, anchors))
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
