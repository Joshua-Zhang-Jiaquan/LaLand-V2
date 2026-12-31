"""Use exactly the native mid and long views of the second-query intervention."""

import argparse
import json
from pathlib import Path
import numpy as np

from donor_65.members import read, sha
from read_paths import run as path_run, LENGTHS
from source_65 import analysis as parent, run as packet
from suffix_cache.engine import N, check
from . import HERE, annotate, decompose, lexical
from .development import protocol

FIRST = [
    "579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073",
    "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98",
    "6750ecb1c1313f1876c15a289a9aec68f5807a43026f98902462a4656c2a2985",
]


def comparisons(native, values, audit):
    check(
        parent.CONDITIONS[1:3] == ("mid", "long")
        and parent.KINDS == ("live", "off")
        and LENGTHS == (16384, 65536),
        "wrong views",
    )
    check(
        set(native) == {"F1", "F2"}
        and all(
            x.shape == (parent.N, 8, 2, N) and x.dtype == np.float64
            for x in native.values()
        ),
        "native shape",
    )
    check(
        values.shape == (parent.N, 2, 8, 2, N) and values.dtype == np.float64,
        "path shape",
    )
    err = np.abs(values[:, :, 7] - native["F2"][:, 1:3])
    check(
        err.size == audit["checked_original_terms"]
        and float(err.max()) == audit["native_fp32_max_abs"]
        and float(err.mean()) == audit["native_fp32_mean_abs"]
        and int((err > 0.0002).sum()) == audit["native_over_0_0002"],
        "native mismatch",
    )
    data = {}
    for kind, i in (("gap", 0), ("paths_live", 0), ("paths_off", 1)):
        for j, k in enumerate(("16", "65")):
            data[kind + "_" + k] = (
                native["F1"][:, j + 1, i] - native["F2"][:, j + 1, i]
                if kind == "gap"
                else values[:, j, 0, i] - values[:, j, 7, i]
            )
        data[kind + "_change"] = data[kind + "_65"] - data[kind + "_16"]
    return data


def run(root, pilot, archive, step, expected, profile_pin, paths_pin):
    meta = protocol()
    check(
        step in (8954, 10882)
        and (step == 10882 or [expected, profile_pin, paths_pin] == FIRST),
        "wrong anchors",
    )
    records = archive / f"source-65-{step}"
    report = archive / f"source-65-{step}.json"
    profile = HERE.parent / f"window_gain/evidence/windows-{step}.json"
    saved = read(report, expected)
    replay, native, labels = packet.recover(
        root, pilot, records, step, profile, profile_pin, saved["receipt"], True
    )
    check(replay == saved and saved["binding"]["not_before"] > step, "source mismatch")
    layout = parent.checked_layout(labels)
    spec, docs, _ = packet.inputs.select(pilot)
    check(spec == read(packet.HERE / "inputs.json", packet.INPUTS), "roster mismatch")
    ids = np.stack([np.frombuffer(x, dtype="<u4") for x in docs])
    check(ids.shape == (parent.N, 65536), "wrong history length")
    known = read(archive / f"read-paths-{step}.json", paths_pin)
    actual, values, membership = path_run.run(
        root,
        pilot,
        step,
        profile,
        records,
        report,
        expected,
        archive / f"read-paths-{step}",
        known["receipt"],
        replay=True,
    )
    check(membership == labels and known == actual, "path membership")
    original = known["results"]["attribution"]
    data = comparisons(native, values, known["audit"])
    masks = lexical(ids)
    terms = {k: decompose(x, masks) for k, x in data.items()}
    summary = parent.summarize(terms, layout, parent.weights(layout))
    for name, group in summary.items():
        for view, sl in (
            ("all", slice(None)),
            ("first", slice(1)),
            ("later", slice(1, None)),
        ):
            row = annotate(group[view], terms[name], masks, sl)
            if name.startswith("paths_"):
                _, kind, w = name.split("_")
                length = {"16": "16384", "65": "65536", "change": "extra"}[w]
                ref = original[kind + "_" + length][view]["total"]
                check(
                    abs(row["all"]["mean"] - ref["mean"]) < 1e-11
                    and np.allclose(
                        row["all"]["ci95"], ref["ci95"], atol=1e-11, rtol=0
                    ),
                    "path effect changed",
                )
    return dict(
        **meta,
        study=sha(Path(__file__)),
        split="training",
        step=step,
        source=expected,
        profile=profile_pin,
        paths=paths_pin,
        parents=parent.N,
        pairs=parent.N // 2,
        targets=parent.N * N,
        lookup=65536,
        views=["mid", "long"],
        audit=known["audit"],
        results=summary,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "archive"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("expected", "profile-pin", "paths-pin"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--step", type=int, choices=(8954, 10882), required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
