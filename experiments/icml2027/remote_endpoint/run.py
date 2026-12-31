"""Reconcile the two training-side development windows and their causal controls."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from donor_65 import run as parent
from donor_65.members import require, sha
from matched_remote import observation as paired
import remote_effect
import scope_pages
from source_131 import run as prior
from window_gain import digest

from . import DESIGN, HERE, LONG, SAMPLES, SCORED, SHORT, GUARD, OFFSET, eligibility

AUDITS = (0, 10)


def code():
    require(
        (paired.LENGTH, paired.SHORT, paired.TARGETS, paired.GUARD)
        == (LONG, SHORT, SCORED, GUARD),
        "different observation geometry",
    )
    files = [
        __file__,
        HERE / "__init__.py",
        eligibility.__file__,
        paired.__file__,
        Path(paired.__file__).parent / "__init__.py",
        scope_pages.__file__,
        scope_pages.lexical.__file__,
        paired.bind.__code__.co_filename,
        parent.custody.__file__,
        parent.load.__code__.co_filename,
        parent.members.__file__,
        remote_effect.__file__,
        remote_effect.verify.__code__.co_filename,
    ]
    return digest([DESIGN, prior.implementation(), *[sha(Path(f)) for f in files]])


def bind(root, pilot, pins, checkpoint, chain):
    h, docs, anchors = eligibility.inputs(root, pilot, pins, checkpoint, chain)
    return (
        dict(
            version="paired-final-development-v1",
            split="development",
            population="constructed",
            arm="F2",
            seed=42,
            step=11778,
            positions=10**10,
            design=DESIGN,
            implementation=code(),
            reader=parent.custody.implementation(4),
            numpy=str(np.__version__),
            torch=str(torch.__version__),
            precision="cpu-bf16",
            **h,
        ),
        docs,
        anchors,
    )


def check_pages(flags, routes):
    ids = np.asarray(routes)
    require(
        ids.shape == (2, 3, 8, 2)
        and ids.dtype.kind in "iu"
        and flags.shape == (2, 7, 8)
        and flags.dtype == np.bool_,
        "ordered page dimensions",
    )
    pos = (LONG - SCORED) // 16 + 2 * np.arange(8)
    require(
        (ids >= 0).all()
        and (ids[:, 0] >= OFFSET).all()
        and (ids < pos[None, None, :, None] - 1).all()
        and (ids[..., 0] != ids[..., 1]).all(),
        "unaligned or repeated historical page",
    )
    for k, j in ((1, 0), (2, 3)):
        absolute = ids[:, k] * 16
        cuts = LONG - SHORT
        exchanged = absolute < cuts - GUARD
        buffer = (absolute >= cuts - GUARD) & (absolute < cuts)
        require(
            np.array_equal(exchanged.any(-1), flags[:, j])
            and np.array_equal(buffer.any(-1), flags[:, j + 1])
            and np.array_equal((ids[:, k] != ids[:, 0]).any(-1), flags[:, j + 2]),
            "address tags differ from actual routing",
        )


def append(root, private, header, docs, rows, receipt):
    path = root / "results" / "iterative-v4-f2-s42" / "step-011778.pt"
    net, identity = parent.load(path, header["checkpoint"], LONG)
    require(
        identity["cycle"] == 4
        and identity["arm"] == "F2"
        and identity["step"] == 11778
        and identity["positions"] == 10**10
        and identity["seed"] == 42
        and not net.training,
        "wrong endpoint",
    )
    for i in range(len(rows), SAMPLES // 2):
        data = np.stack(
            [np.frombuffer(d, dtype="<u4") for d in docs[2 * i : 2 * i + 2]]
        )
        ids = torch.from_numpy(data.astype(np.int64))
        loss, flags, routes = paired.measure(net, ids, audit=i in AUDITS)
        check_pages(flags, routes)
        record = prior.encode(i, loss, flags, routes)
        result = prior.decode(i, record)
        path = private / parent.FILES[i + 1]
        parent.custody.emit(path, record)
        require(record == parent.custody.consume(receipt, path), "changed measurement")
        rows.append(result)
        print(
            i + 1,
            "pairs complete receipt=" + receipt.hexdigest(),
            file=sys.stderr,
            flush=True,
        )


def compare(rows, anchors):
    require(
        len(rows) == 20
        and anchors.shape == (40,)
        and anchors.dtype == np.float64
        and np.isfinite(anchors).all()
        and anchors.min() >= 0,
        "incomplete matched observations",
    )
    v, f, ordered = zip(*rows, strict=True)
    loss, flags = np.concatenate(v), np.concatenate(f)
    result = remote_effect.summarize(loss, flags)
    effects = prior.analysis.effects(loss)
    require(set(result["effects"]["all"]) == set(effects), "inconsistent contrasts")
    for key, x in effects.items():
        require(
            np.isclose(
                x.mean(), result["effects"]["all"][key]["mean"], atol=2e-12, rtol=0
            ),
            "different intervention arithmetic",
        )
    discrepancy = loss[:, 4].astype(np.float64).mean(axis=-1) - anchors
    match = dict(
        reported_gpu_nll=float(anchors.mean()),
        cpu_minus_gpu=float(discrepancy.mean()),
        max_abs_per_history=float(np.abs(discrepancy).max()),
    )
    return dict(results=result, anchor_comparison=match, ordered=digest(ordered))


def run(root, pilot, pins, checkpoint, chain, private, receipt=None, replay=False):
    require(torch.get_num_threads() == 1, "one CPU thread required")
    header, docs, anchors = bind(root, pilot, pins, checkpoint, chain)
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not (private / "bind.json").exists():
            require(
                not private.is_symlink()
                and receipt is None
                and not any(private.iterdir()),
                "use a fresh private directory",
            )
            parent.custody.emit(private / "bind.json", header)
    stored, h = parent.snapshot(private, receipt, replay)
    require(digest(stored[0]) == digest(header), "changed binding")
    rows = [prior.decode(j, row) for j, row in enumerate(stored[1:])]
    if len(rows) < 20:
        require(not replay, "incomplete archive")
        append(root, private, header, docs, rows, h)
    return dict(binding=header, receipt=h.hexdigest(), **compare(rows, anchors))


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "private"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--pins", nargs=2, required=True, metavar=("AT_11650", "AT_11778"))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--chain", required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
