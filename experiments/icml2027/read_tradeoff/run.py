"""Replay the pre-exposure F2 paths and evaluate the equal-index comparison."""

import argparse
import json
from pathlib import Path
import numpy as np

from donor_65.members import read, sha
from match_scope.mechanism import FIRST
from read_paths import run as path_run, LENGTHS
from source_65 import analysis as parent, run as packet
from suffix_cache.engine import N, check
from suffix_transfer.run import SOURCE
from . import reweight, contrast, WIDTHS, NEURAL, ROUNDS

HERE = Path(__file__).resolve().parent
PLAN = "6bb98d3e354418f5e6f4fd5b3f572df10b7be7912bd2afdb2e73a7aeb12a71e7"


def run(root, pilot, archive, step, expected, profile_pin, paths_pin):
    check(
        sha(HERE / "DESIGN.md") == PLAN
        and all(sha(HERE.parent / "suffix_cache" / f) == v for f, v in SOURCE.items()),
        "protocol changed",
    )
    check(
        step in (8954, 10882)
        and (step == 10882 or [expected, profile_pin, paths_pin] == FIRST),
        "unregistered source",
    )
    profile = HERE.parent / f"window_gain/evidence/windows-{step}.json"
    known = read(archive / f"read-paths-{step}.json", paths_pin)
    check(
        known["binding"]["pilot"] == profile_pin == sha(profile)
        and known["binding"]["prior"] == expected
        and known["binding"]["step"] == step
        and known["binding"]["arm"] == "F2"
        and known["binding"]["split"] == "training",
        "wrong profile",
    )
    replay, raw, labels = path_run.run(
        root,
        pilot,
        step,
        profile,
        archive / f"source-65-{step}",
        archive / f"source-65-{step}.json",
        expected,
        archive / f"read-paths-{step}",
        known["receipt"],
        replay=True,
    )
    check(
        known == replay and LENGTHS == WIDTHS and parent.KINDS == ("live", "off"),
        "subset replay",
    )
    layout = parent.checked_layout(labels)
    spec, docs, _ = packet.inputs.select(pilot)
    check(spec == read(packet.HERE / "inputs.json", packet.INPUTS), "roster drift")
    ids = np.stack([np.frombuffer(x, dtype="<u4") for x in docs])
    data, audit = reweight(ids, raw)
    measures = contrast(data)
    summary = parent.summarize(
        {"loss": data, "effect": measures}, layout, parent.weights(layout)
    )
    for w, width in zip(NEURAL, WIDTHS, strict=True):
        for i, r in enumerate(ROUNDS):
            source = known["results"]["losses"][str(width)]["live"][i * 7]
            check(
                abs(summary["loss"]["all"][f"{w}_{r}_none"]["mean"] - source) < 1e-11,
                "native mean mismatch",
            )
        for view in ("all", "first", "later"):
            ref = known["results"]["attribution"]["live_" + str(width)][view]["total"]
            now = summary["effect"][view][f"second_{w}_none"]
            check(
                abs(now["mean"] - ref["mean"]) < 1e-11
                and np.allclose(now["ci95"], ref["ci95"], atol=1e-11, rtol=0),
                "query mismatch",
            )
    return dict(
        step=step,
        seed=42,
        draws=10000,
        split="training",
        targets=N * parent.N,
        pairs=parent.N // 2,
        arm="F2",
        protocol=PLAN,
        source=expected,
        profile=profile_pin,
        paths=paths_pin,
        index=SOURCE,
        analysis=sha(HERE / "__init__.py"),
        study=sha(Path(__file__)),
        primary="regret",
        audit=audit,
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
