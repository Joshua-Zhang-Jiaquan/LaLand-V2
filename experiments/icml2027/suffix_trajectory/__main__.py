"""Verify both authenticated training archives and emit only paired aggregate changes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from donor_65.members import read, require, sha
from . import change, selected, LAYOUT

HERE = Path(__file__).resolve().parent
PLAN = "82c186801cbdcca1da064610f5c2125f214dc4a59100859202f0da8c0648e234"
EARLY = "9674c4431876f9ecf7a23c2b0fa72a079a522abf778d08561ee295fb7b704a6b"
STEPS = (8954, 10882)


def digest(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def canonical(item):
    return json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False)


def originals():
    # The historical launcher supplies the audited reader snapshot in its isolated process.
    from source_65 import trajectory
    from suffix_history import run

    require(
        trajectory.STEPS == STEPS
        and sha(Path(trajectory.__file__))
        == "a84be1f584dad928402552805e1e8020199fd005b735852c575033f9fc8377a4",
        "changed cohort verifier",
    )
    return run, trajectory.same_cohort


def linked(histories, sources, same_cohort):
    """Enforce an identical source roster, selection, redirect and cache implementation."""
    same_cohort(*sources)
    fixed = []
    for step, summary, packet in zip(STEPS, histories, sources, strict=True):
        h, parent = summary["binding"], packet["binding"]
        require(
            h["step"] == parent["step"] == step
            and h["split"] == "training diagnostic"
            and h["eligible_for_selection"] is False
            and h["shape"] == [110, 65536]
            and h["pairs"] == 55
            and h["targets"] == 28160
            and h["draws"] == 10000
            and h["seed"] == 42
            and h["endpoint"] == "F2_native16.posterior_length"
            and h["inputs"] == parent["inputs"]
            and h["profile"] == parent["profile"]
            and digest(packet["receipt"])
            and all(digest(v) for v in parent["gate_chains"].values()),
            "wrong training diagnostic or parent",
        )
        header = {k: v for k, v in h.items() if k not in ("step", "profile", "archive")}
        # Only score-dependent floating-point discrepancies may vary across checkpoints.
        audit = dict(summary["audit"])
        require(
            0 <= audit.pop("max_abs_loss") < 1e-10
            and 0 <= audit.pop("max_abs_product_residual") < 1e-9
            and audit["history_count"] == 440
            and audit["paths"] == 1760,
            "cache replay failed the original checks",
        )
        fixed.append(canonical([header, audit]))
    require(fixed[0] == fixed[1], "cache methods or lookup activity changed")


def replay(original, root, pilot, step, private, profile, report, saved):
    """Tap the original scorer in a private function copy without changing its output."""
    from confirmation_training.binding import bind

    captured = []

    def record(**params):
        ids, base, layout = original.material(**params)
        require(
            ids.shape == (110, 65536)
            and ids.dtype == np.dtype("<u4")
            and ids.flags.c_contiguous
            and layout == LAYOUT,
            "wrong token histories",
        )
        captured.append(hashlib.sha256(memoryview(ids)).digest())
        return ids, base, layout

    # material() always calls source_65.run.recover with the receipt and replay=True.
    # The original attach() and admit() check the profile and all promotion chains.
    binding = saved["binding"]
    actual, scores = bind(original.run, material=record)(
        root=root,
        pilot=pilot,
        step=step,
        folder=private,
        profile=profile,
        report=report,
        expected=binding["archive"],
        profile_pin=binding["profile"],
    )
    require(
        len(captured) == 1 and canonical(actual) == canonical(saved),
        "history summary failed exact replay",
    )
    return captured[0], selected(scores)


def checked(root, pilot, private, profile, report, history, expected):
    require(sha(HERE / "DESIGN.md") == PLAN, "trajectory registration changed")
    require(
        all(len(x) == 2 for x in (private, profile, report, history, expected))
        and expected[0] == EARLY
        and expected[0] != expected[1]
        and all(map(digest, expected)),
        "need two ordered, externally pinned endpoints",
    )
    histories = [read(p, h) for p, h in zip(history, expected, strict=True)]
    sources = [read(p, h["binding"]["archive"]) for p, h in zip(report, histories, strict=True)]
    original, same_cohort = originals()
    linked(histories, sources, same_cohort)
    rows = []
    for args in zip(STEPS, private, profile, report, histories, strict=True):
        rows.append(replay(original, root, pilot, *args))
    (ids0, first), (ids1, last) = rows
    require(ids0 == ids1, "different ordered token histories")
    return dict(
        version="suffix-history-change-v1",
        registration=PLAN,
        implementation={name: sha(HERE / name) for name in ("__init__.py", "__main__.py")},
        steps=list(STEPS),
        direction="late_minus_early",
        split="training diagnostic",
        eligible_for_selection=False,
        histories=list(expected),
        archives=[h["binding"]["archive"] for h in histories],
        profiles=[h["binding"]["profile"] for h in histories],
        receipts=[s["receipt"] for s in sources],
        inputs=histories[0]["binding"]["inputs"],
        pairs=55,
        parents=110,
        targets=28160,
        domain_pairs=dict(LAYOUT),
        seed=42,
        draws=10000,
        primary="F2_native16.all.posterior_length",
        results=change(first, last),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("root", "pilot"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("private", "profile", "report", "history", "expected"):
        p.add_argument("--" + k, nargs=2, type=str if k == "expected" else Path, required=True)
    print(json.dumps(checked(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False))
