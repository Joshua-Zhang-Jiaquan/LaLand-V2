"""Read only frozen aggregate reports and reconcile each study separately."""

from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {
    "pointer_posterior/crop/f2-8954.json": "5e6e47ba3a7d2dc0f0ce259c0db7a85e66eb216cb4a27a8b188e75fe4d8811fa",
    "source_far/evidence/step-8954.json": "2ee0410ec6b89dde6496f62646d0791765afb082f96220dbc229d713d88b2736",
}
# Whole reciprocal pairs per domain, as recorded in the respective study reports.
PACKED = {"english": 10, "chinese": 10}
FUTURE = {"en": 16, "zh": 7, "math": 16, "qa": 16}
RULES = {
    "native": "Native",
    "cued": "Fixed cue",
    "static": "Equal weights",
    "reset": "32-token reset",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(raw, digest):
    check(sha256(raw).hexdigest() == digest, "Aggregate digest mismatch")
    return json.loads(raw)


def inputs():
    return tuple(pinned((HERE.parent / p).read_bytes(), h) for p, h in PINS.items())


def fields(d, **expected):
    for k, v in expected.items():
        check(type(d.get(k)) is type(v) and d[k] == v, f"Unexpected {k}")


def close(x, y):
    check(isclose(x, y, rel_tol=0, abs_tol=1e-12), "Inconsistent contrast arithmetic")


def estimate(d, counts):
    lo, hi = d["ci95"]
    check(isfinite(lo) and lo <= d["mean"] <= hi and isfinite(hi), "Invalid interval")
    by = d["by_domain"]
    check(by.keys() == counts.keys(), "Unexpected domain roster")
    close(d["mean"], sum(by[k] * n for k, n in counts.items()) / sum(counts.values()))
    if counts == PACKED:
        nums = [d[k] for k in ("positive", "negative", "tied")]
        check(all(type(n) is int and n >= 0 for n in nums) and sum(nums) == 20, "Pair counts")
    return (d["mean"], *(by[k] for k in counts))


def controls(d):
    fields(
        d,
        blocks=880,
        threshold=2e-5,
        original_isolated=False,
        original_numerical_check=False,
        confined_to_boundary=True,
        risk_blocks=1,
        buffered_isolated=True,
    )
    fields(d["ordinary"], affected=1, outside_buffer=0, bank_mismatches=1, loss_mismatches=1)
    check(d["ordinary"]["max_abs"] > d["threshold"], "Missing unbuffered failure")
    fields(
        d["buffered"],
        affected=0,
        outside_buffer=0,
        bank_mismatches=0,
        loss_mismatches=0,
        max_abs=0.0,
    )


def verify(a, b):
    fields(
        a["binding"],
        arm="F2",
        precision="cpu-bf16",
        step=8954,
        seed=42,
        split="development",
        version="paired-short-v1",
    )
    fields(
        a,
        suffixes=40,
        targets=10240,
        paired_units=20,
        draws=10000,
        seed=42,
        native_reference=40,
        split="development",
        domains=list(PACKED),
        primary="length_static",
    )
    fields(
        b["binding"],
        checkpoint=a["binding"]["model"],
        paired=55,
        retained=16384,
        seed=42,
        split="training",
        step=8954,
        version="isolated-16k-swap-v1",
    )
    fields(b["results"], parents=110, paired_clusters=55, targets=28160, draws=10000, seed=42)
    controls(b["results"]["isolation"])

    crop = a["results"]
    for key in RULES:
        length = estimate(crop["length_" + key], PACKED)
        short = estimate(crop["loss16_" + key], PACKED)
        full = estimate(crop["loss65_" + key], PACKED)
        for x, y, z in zip(length, short, full, strict=True):
            close(x, y - z)
        check(
            crop["length_" + key]["ci95"][0] < 0 and a["absolute"][key] is False,
            "Unexpected length decision",
        )

    contrasts = b["results"]["contrasts"]
    keys = (
        "native_gain",
        "buffered_native_identity",
        "buffered_isolated",
        "buffered_forced_pointer_off",
        "buffered_forced_zero",
    )
    for key in keys:
        slots = [estimate(contrasts[s][key], FUTURE) for s in ("all", "first", "later")]
        for mean, first, later in zip(*slots, strict=True):
            close(mean, (first + 31 * later) / 32)
    for slot in ("all", "first", "later"):
        m = contrasts[slot]
        zero = m["buffered_forced_zero"]
        fields(zero, mean=0.0, ci95=[0.0, 0.0], by_domain=dict.fromkeys(FUTURE, 0.0))
        check(
            m["buffered_isolated"] == m["buffered_forced_pointer_off"],
            "Isolation inconsistent with exact zero control",
        )


def records(a, b):
    verify(a, b)
    rows = []

    def append(panel, name, key, measure):
        crop = panel == "A"
        study = a["results"] if crop else b["results"]["contrasts"]["all"]
        result = study[key]
        swapped = measure != "length"
        rows.append(
            dict(
                panel=panel,
                population="packed development" if crop else "pre-exposure training",
                units=a["suffixes"] if crop else b["results"]["parents"],
                pairs=a["paired_units"] if crop else b["results"]["paired_clusters"],
                targets=a["targets"] if crop else b["results"]["targets"],
                label=name,
                measure=measure,
                source_key=key,
                mean_nats_per_target=result["mean"],
                ci95_low=result["ci95"][0],
                ci95_high=result["ci95"][1],
                swapped_tokens=48896 if swapped else None,
                retained_tokens=16640 if swapped else None,
                draws=10000,
                seed=42,
                model="F2",
                step=8954,
                checkpoint_sha256=a["binding"]["model"],
            )
        )

    for rule, label in RULES.items():
        append("A", label, "length_" + rule, "length")
    append("B", "Native length", "native_gain", "length")
    append("B", "Native swap penalty", "buffered_native_identity", "buffered_swap")
    append("B", "Isolated linear effect", "buffered_isolated", "buffered_interaction")
    return rows
