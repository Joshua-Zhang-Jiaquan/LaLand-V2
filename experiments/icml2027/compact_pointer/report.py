"""Numerical audit first, then whole-pair CPU component timing."""

import json
from pathlib import Path

import numpy as np
import torch

from donor_65.members import read, require, sha
from scope_stats import _mix
from source_131 import inputs
from . import capture, timing


def compare(ref, alt, exact):
    require(
        ref.shape == alt.shape
        and ref.dtype == alt.dtype == np.float64
        and np.isfinite(ref).all()
        and np.isfinite(alt).all(),
        "invalid NLL arrays",
    )
    diff = ref.view(np.uint64) != alt.view(np.uint64)
    delta = np.abs(alt - ref)
    bad = diff if exact else delta > 2e-6 + 1e-5 * np.abs(ref)
    return dict(
        elements=int(ref.size),
        different=int(diff.sum()),
        violations=int(bad.sum()),
        max_absolute=float(delta.max(initial=0.0)),
    )


def scores(native, trial, flags):
    require(
        native.shape == trial.shape == (36, 2, 2, 4, 8, 32)
        and flags.shape == (36, 2, 2, 8)
        and flags.dtype == np.bool_,
        "wrong benchmark scores",
    )

    def parts(values):
        g, a, p, d = np.moveaxis(values, 3, 0)
        return dict(
            global_fp64=g, native_fp32=p, disabled=d, restricted=a, mixed=_mix(g, a)
        )

    ref = parts(native)
    alt = parts(trial)
    out = {}
    for k in ref:
        exact = k not in ("restricted", "mixed")
        out[k] = compare(ref[k], alt[k], exact)
        if not exact:
            out[k + "_unchanged"] = compare(ref[k][~flags], alt[k][~flags], True)
            out[k + "_redirected"] = compare(ref[k][flags], alt[k][flags], False)
    return out


def verdict(bench, losses):
    ok = bool(
        bench["address_passed"] and all(r["violations"] == 0 for r in losses.values())
    )
    lower = bench["timing"]["primary"]["ci95"]
    return dict(
        numerical=ok,
        cpu_component_improved=bool(
            ok and lower is not None and lower[0] is not None and lower[0] > 1
        ),
    )


def summarize(witness, rows, native):
    require(
        len(rows) == len(native) == witness["pairs"] == 36, "incomplete compact replay"
    )
    orig, changed, _ = zip(*native, strict=True)
    trial, tests, reports = zip(*rows, strict=True)
    flags = np.stack(changed)
    losses = scores(np.stack(orig), np.stack(trial), flags)
    roster = read(inputs.HERE / "roster.json", inputs.ROSTER)
    require(
        roster["split"] == "training"
        and roster["pairs"] == 36
        and roster["selected"] == dict(en=6, math=66, zh=0, qa=0),
        "changed training inventory",
    )
    # The verified roster constructs consecutive reciprocal pairs by domain.
    labels = [k for k in inputs.DOMAINS for _ in range(roster["selected"][k] // 2)]
    bench = timing.summarize(labels, list(reports))
    require(
        bench["changed_blocks"] == int(flags.sum()) == 75
        and bench["changed_histories"] == int(flags.any(-1).sum()) == 52,
        "changed workload",
    )
    flat = sum(tests, [])
    require(len(flat) == 8, "missing controls")
    return dict(
        version="compact-10882-timing-v1",
        split="training",
        step=10882,
        mode="one_cpu_thread_bf16_autocast",
        reader="F2",
        archive=witness,
        code={
            k: sha(Path(f))
            for k, f in (
                ("analysis", __file__),
                ("timing", timing.__file__),
                ("mixture", _mix.__code__.co_filename),
            )
        },
        workload=dict(
            reference=8 * bench["changed_histories"],
            compact=bench["changed_blocks"],
            blocks=int(flags.size),
            alternate_repeats=6,
            orders=2,
            dense_positions=sum(t["dense_positions"] for t in flat),
            mutations=sum(t["mutations_checked"] for t in flat),
            maxima={k: max(t[k] for t in flat) for k in capture.c.LIMITS},
        ),
        timing=bench,
        likelihood=losses,
        checks=verdict(bench, losses),
    )


if __name__ == "__main__":
    cli = capture.parser()
    args = cli.parse_args()
    require(
        args.replay and args.receipt, "a completed prior timing receipt is required"
    )
    torch.set_num_threads(1)
    out = summarize(*capture.recover(**vars(args)))
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
