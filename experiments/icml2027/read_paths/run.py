"""Run or replay a private paired archive against the independently scored endpoints."""

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
import torch

from copy_state import dense, extract
from donor_65.members import require, sha
from source_65 import analysis
from source_far import run as previous
from stable_copy import LIMIT, normalize
from window_gain import digest

from . import LENGTHS, summarize
from . import measure as experiment

HERE = Path(__file__).parent
AUDIT = frozenset(int(i) for i in np.cumsum([0, *analysis.SIZES[:-1]]) // 2)
N = analysis.N
FILES = previous.FILES
snapshot = previous.snapshot
custody = previous.custody


def attach(root, pilot, step, profile, records, report, expected):
    h, docs, labels, _, prior = previous.attach(
        root, pilot, step, profile, records, report, expected
    )
    require(
        h["split"] == "training"
        and h["step"] == step
        and h["seed"] == 42
        and h["paired"] == 55
        and h["study"] == expected,
        "different cohort",
    )
    source = digest(
        [
            sha(Path(f))
            for f in (
                __file__,
                HERE / "DESIGN.md",
                HERE / "__init__.py",
                experiment.__file__,
                previous.__file__,
                previous.observation.__file__,
                dense.__file__,
                extract.__file__,
                normalize.__code__.co_filename,
                previous.primary.__file__,
                analysis.__file__,
                custody.__file__,
            )
        ]
    )
    binding = dict(
        version="f2-second-query-v1",
        seed=42,
        split="training",
        arm="F2",
        step=step,
        checkpoint=h["checkpoint"],
        prior=expected,
        inputs=h["inputs"],
        pilot=sha(profile),
        precision="cpu-bf16-fp64",
        source=source,
        attached=digest(h),
        torch=str(torch.__version__),
        numpy=np.__version__,
        audited_pairs=len(AUDIT),
    )
    return binding, docs, labels, prior


def score(j, docs, net):
    rows = []
    originals = []
    addresses = []
    worst = 0.0
    for doc in docs[2 * j : 2 * j + 2]:
        x = torch.from_numpy(np.frombuffer(doc, dtype="<u4").astype(np.int64))[None]
        sample = []
        native = []
        routes = []
        for length in LENGTHS:
            values, old, gap, choices = experiment.measure(
                net, x[:, -length:], audit=j in AUDIT
            )
            sample.append(values)
            native.append(old)
            routes.append(choices)
            worst = max(worst, gap)
        rows.append(np.stack(sample))
        originals.append(np.stack(native))
        addresses.append(routes)
    return encode(j, np.stack(rows), np.stack(originals), addresses, worst)


def encode(j, loss, legacy, pages, worst):
    require(
        loss.shape == (2, 2, 8, 2, 256)
        and loss.dtype == np.float64
        and legacy.shape == (2, 2, 2, 256)
        and legacy.dtype == np.float32,
        "wrong path output",
    )
    return dict(
        index=j,
        addresses=pages,
        checked=(j in AUDIT),
        worst=worst,
        values=base64.b64encode(loss.astype("<f8", copy=False).tobytes()).decode(
            "ascii"
        ),
        native=base64.b64encode(legacy.astype("<f4", copy=False).tobytes()).decode(
            "ascii"
        ),
    )


def decode(j, record, prior):
    require(
        set(record) == {"index", "addresses", "checked", "worst", "values", "native"}
        and type(j) is int
        and 0 <= j < 55
        and type(record["index"]) is int
        and record["index"] == j
        and record["checked"] is (j in AUDIT)
        and type(record["worst"]) is float
        and 0 <= record["worst"] < LIMIT
        and (j in AUDIT or record["worst"] == 0),
        "bad path archive",
    )
    values = np.frombuffer(
        base64.b64decode(record["values"], validate=True), dtype="<f8"
    ).reshape(2, 2, 8, 2, 256)
    native = np.frombuffer(
        base64.b64decode(record["native"], validate=True), dtype="<f4"
    ).reshape(2, 2, 2, 256)
    require(
        np.isfinite(values).all()
        and np.min(values) >= 0
        and np.array_equal(values[:, :, :4, 1], values[:, :, 4:, 1])
        and np.array_equal(native, prior[2 * j : 2 * j + 2, 1:3]),
        "pointer leaked or native scores disagree",
    )
    pages = np.asarray(record["addresses"])
    require(
        pages.shape == (2, 2, 16) and pages.dtype.kind in "iu", "bad address inventory"
    )
    for i, width in enumerate(LENGTHS):
        a = pages[:, i].reshape(2, 8, 2)
        end = np.arange(width - 256, width, 32)[None, :, None] // 16 - 1
        require(
            (a >= 0).all() and (a < end).all() and (a[..., 0] != a[..., 1]).all(),
            "unavailable or duplicate pages",
        )
    return values, record["worst"], digest(record["addresses"])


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
    h, docs, labels, prior = attach(
        root, pilot, step, profile, records, report, expected
    )
    if not replay:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(
            private.resolve() == private and (private.stat().st_mode & 0o077) == 0,
            "need an absolute private directory",
        )
        if not (private / "bind.json").exists():
            require(
                not any(private.iterdir()) and receipt is None,
                "unexpected private state",
            )
            custody.emit(private / "bind.json", h)
    cached, chain = snapshot(private, receipt, replay)
    require(cached[0] == h, "mismatched attribution inputs")
    rows = [decode(j, r, prior) for j, r in enumerate(cached[1:])]
    if len(rows) < N // 2:
        require(
            not replay and torch.get_num_threads() == 1,
            "incomplete replay or excess threads",
        )
        file = root / "results/iterative-v4-f2-s42" / f"step-{step:06d}.pt"
        net, model_id = previous.primary.parent.load(file, h["checkpoint"], 65536)
        require(
            model_id["arm"] == "F2"
            and model_id["seed"] == 42
            and model_id["step"] == step
            and model_id["cycle"] == 4,
            "incompatible checkpoint",
        )
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for j in range(len(rows), N // 2):
                item = score(j, docs, net)
                sample = decode(j, item, prior)
                dest = private / FILES[j + 1]
                custody.emit(dest, item)
                require(
                    item == custody.consume(chain, dest), "read-after-write mismatch"
                )
                rows.append(sample)
                print(
                    j + 1,
                    "pairs complete receipt=" + chain.hexdigest(),
                    file=sys.stderr,
                    flush=True,
                )
    scores, errors, addresses = zip(*rows, strict=True)
    values = np.concatenate(scores)
    raw_error = np.abs(values[:, :, 7] - prior[:, 1:3])
    final = dict(
        binding=h,
        receipt=chain.hexdigest(),
        routes=digest(addresses),
        audit=dict(
            checked_parents=2 * len(AUDIT),
            checked_dense_terms=2 * len(AUDIT) * 2 * 8 * 256,
            checked_original_terms=int(raw_error.size),
            assembly_max_abs=max(errors),
            native_fp32_max_abs=float(raw_error.max()),
            native_fp32_mean_abs=float(raw_error.mean()),
            native_over_0_0002=int((raw_error > 0.0002).sum()),
        ),
        results=summarize(values, labels),
    )
    return final, values, labels


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "profile", "records", "report", "private"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--step", type=int, choices=(8954, 10882), required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--receipt")
    p.add_argument("--replay", action="store_true")
    print(
        json.dumps(
            run(**vars(p.parse_args()))[0], sort_keys=True, allow_nan=False, indent=2
        )
    )
