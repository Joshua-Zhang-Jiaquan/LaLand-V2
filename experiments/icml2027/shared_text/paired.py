"""Regrade identical 4K text and resample whole documents with shared byte denominators."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from data import check, sha
from evaluation.long_context import digest
from . import BYTES, PANEL, TARGET, compare, reader_restart, report, restart, texts

HERE = Path(__file__).parent
NAMES = ("F1", "F2", "H1", "H2")
REF = "Qwen3.5-4B"
DRAWS = 10000


def estimate(meta, columns):
    """All methods follow the same draws. Recompute bytes inside each replicate."""
    check(
        len(meta) == 16 and set(columns) == {REF, *NAMES, *(k + "_off" for k in NAMES)},
        "wrong inventory",
    )
    sizes = np.array([v["nbytes"] for v in meta])
    groups = np.asarray([v["domain"] for v in meta])
    check(
        sizes.dtype.kind in "iu" and (sizes > 0).all() and set(groups) == set(BYTES),
        "incomplete byte denominators",
    )
    indices = np.stack([np.flatnonzero(groups == d) for d in BYTES])
    check(indices.shape == (4, 4), "four documents per domain required")
    check(
        [int(x) for x in sizes[indices].sum(-1)] == list(BYTES.values()),
        "changed domain lengths",
    )
    keys = tuple(columns)
    losses = np.array([columns[k] for k in keys]).T
    check(
        losses.shape == (16, len(keys))
        and np.isfinite(losses).all()
        and (losses > 0).all(),
        "invalid losses",
    )
    nbits = losses * (TARGET / math.log(2))
    selected = np.random.default_rng(42).integers(4, size=(DRAWS, 4, 4))
    slots = indices[np.arange(4)[None, :, None], selected]

    def average(i):
        # Form domain ratios of sums before macro averaging.
        return (nbits[i].sum(-2) / sizes[i].sum(-1)[..., None]).mean(-2)

    sample = average(slots)
    mean = average(indices)
    by_model = {}
    for i, k in enumerate(keys):
        by_model[k] = dict(
            bpb=float(mean[i]), ci95=np.quantile(sample[:, i], [0.025, 0.975]).tolist()
        )

    def contrast(a, b):
        i, j = keys.index(a), keys.index(b)
        interval = np.quantile(sample[:, i] - sample[:, j], [0.025, 0.975])
        units = nbits[:, i] - nbits[:, j]
        return dict(
            change=float(mean[i] - mean[j]),
            ci95=interval.tolist(),
            by_domain={d: float(units[groups == d].sum() / BYTES[d]) for d in BYTES},
            lower=int((units < 0).sum()),
            higher=int((units > 0).sum()),
        )

    deltas = [(x, REF) for x in NAMES] + [(x, x + "_off") for x in NAMES]
    deltas.extend([("F2", "F1"), ("F2_off", "F1_off"), ("H2", "H1"), ("H1", "F2")])
    return dict(
        draws=DRAWS,
        seed=42,
        documents=16,
        target_bytes=sum(BYTES.values()),
        method="equal-domain-ratio-of-sums",
        models=by_model,
        differences={a + "_minus_" + b: contrast(a, b) for a, b in deltas},
    )


def run(pilot, primary, base, folder, step, receipts):
    check(step in (6144, 8834) and len(receipts) == 4, "unavailable reader results")
    path = HERE / f"step-{step}.json"
    original = json.loads(path.read_bytes())
    check(
        original["step"] == step and original["split"] == "development",
        "wrong aggregate",
    )
    sample = texts(pilot, primary, base)
    meta = [r for r, _ in sample]
    prior = original["reference"]
    check(
        prior["registration"]["info"]["model"] == "Qwen/" + REF
        and prior["panel"] == PANEL,
        "different reference",
    )
    ref, receipt = restart.collect(
        folder / "verifiedref-4b", prior["registration"], sample, None, prior["receipt"]
    )
    check(
        receipt == prior["receipt"]
        and all(prior[k] == v for k, v in report(ref).items()),
        "reference changed",
    )
    columns = {REF: [v for _, v in ref]}
    for k, pin in zip(NAMES, receipts, strict=True):
        r = original["readers"][k]
        compare.validate(r)
        ident = r["identity"]
        check(ident["arm"] == k and ident["step"] == step, "wrong reader")
        info = reader_restart.registration(ident, ident["checkpoint"])
        pairs, pin2 = reader_restart.recover(
            folder / f"shared-{k}-{step}", info, sample, None, pin
        )
        check(
            pin2 == pin and reader_restart.summary(info, pairs) == r, "reader changed"
        )
        for suffix, key in (("", "nll"), ("_off", "head_off_nll")):
            columns[k + suffix] = [v[key] for _, v in pairs]
    result = estimate(meta, columns)
    for k, v in result["models"].items():
        model = prior if k == REF else original["readers"][k[:2]]
        if k.endswith("_off"):
            model = model["copy_off"]
        check(abs(v["bpb"] - model["macro_bpb"]) < 1e-12, "replayed mean changed")
    return dict(
        split="development",
        panel=PANEL,
        step=step,
        implementation=digest(
            [
                sha(p)
                for p in (
                    __file__,
                    compare.__file__,
                    restart.__file__,
                    reader_restart.__file__,
                    HERE / "__init__.py",
                )
            ]
        ),
        inputs=sha(path),
        reference=receipt,
        receipts=dict(zip(NAMES, receipts, strict=True)),
        **result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("pilot", "primary", "base", "folder"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--step", type=int, choices=(6144, 8834), required=True)
    p.add_argument(
        "--receipts", nargs=4, required=True, metavar=("F1", "F2", "H1", "H2")
    )
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
