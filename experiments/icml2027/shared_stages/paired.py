"""Same causal controls and paired byte-weighted changes at a registered boundary."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from donor_65.members import read, sha, require
from shared_overlay import capture as base, paired, run as previous
from shared_overlay_verify import verify
from shared_text import PANEL, texts
from . import capture

OLD = "788641dff7071ea8d72aa85ad76437de9ea5bfb0f3c953bc68287b7177a998da"


def grade(meta, tokens, raw, qwen):
    """The historical scorer labels the two student streams F2 and F2_off."""
    terms, audit = previous.paths(
        tokens, dict(F2=raw["native"], F2_off=raw["pointer_off"], Qwen=qwen)
    )
    summary = paired.summarize(meta, terms)
    decision = verify(meta, terms, summary)
    require(decision == summary["evidence_of_narrowing"], "independent gap check")
    scores = paired._estimates(*paired._panel(meta, terms))
    return scores, summary, audit


def old_inputs(sample, archive, folder):
    parent = read(base.HERE / "paired-9728.json", OLD)
    entry = parent["binding"]
    require(
        entry["step"] == 9728
        and entry["panel"] == PANEL
        and entry["split"] == "development"
        and entry["history"] == base.ORIGINAL
        and entry["protocol"] == base.PROTOCOL
        and all(sha(base.HERE.parent / p) == h for p, h in entry["files"].items()),
        "wrong shared likelihood sources",
    )
    raw = {}
    for key in ("Qwen", "F2"):
        expected = entry["receipts"][key]
        terms, _, seen = base.collect(key, sample, archive, folder / key, expected)
        require(seen == expected, "previous receipt changed")
        raw.update(terms)
    require(set(raw) == set(paired.READERS), "previous model inventory")
    return parent, raw


def compare(before, after, policy):
    require(
        policy in paired.RULES
        and np.array_equal(before["Qwen"][policy], after["Qwen"][policy]),
        "different reference or policy",
    )
    return paired._describe(before["F2"][policy] - after["F2"][policy])


def individual(arm, reference, summary, observations, old, model, audit):
    """Retain identities in outer keys. Map the historical two-stream score keys by role."""
    require(summary["scores"]["Qwen"] == reference["scores"]["Qwen"], "reference moved")
    error = {}
    for k, s in zip(capture.FIELDS, ("F2", "F2_off"), strict=True):
        original = np.asarray([o[k] for o in observations[1]])
        means = observations[0][k].mean(axis=1)
        err = float(np.max(np.abs(means - original)))
        require(err < 1e-5, "unreconciled rounding")
        error[k] = err
    outcome = dict(
        native=summary["scores"]["F2"],
        pointer_off=summary["scores"]["F2_off"],
        gap=summary["gaps"],
        gap_reduction_by_policy=summary["narrowing"],
        pointer_gain=summary["pointer_gain"],
        max_abs_document_rounding_nats=error,
        audit=audit,
    )
    if arm == "F2":
        delta = {policy: compare(old, model, policy) for policy in paired.RULES}
        for policy, x in delta.items():
            before = reference["gaps"][policy]["mean"]
            after = outcome["gap"][policy]["mean"]
            require(abs(before - after - x["mean"]) < 1e-12, "paired change identity")
        outcome["gap_reduction_since_9728"] = delta
    return outcome


def cross(views):
    require(tuple(views) == capture.ARMS, "four readers required")
    return {
        a
        + "_minus_"
        + b: {
            k: {
                r: (
                    compare(views[a], views[b], r)
                    if k == "native"
                    else paired._describe(views[a]["F2_off"][r] - views[b]["F2_off"][r])
                )
                for r in paired.RULES
            }
            for k in capture.FIELDS
        }
        for a, b in (("F1", "F2"), ("H1", "H2"), ("H2", "F2"))
    }


def evaluate(pilot, primary, base_dir, archive, overlay, step, boundaries, receipts):
    require(
        type(step) is int
        and step in capture.STEPS
        and len(boundaries) == len(receipts)
        and len(boundaries) in (1, 4)
        and len(set(receipts)) == len(receipts)
        and all(capture.boundaries.pin(x) for x in [*boundaries, *receipts]),
        "one F2 or four ordered receipts required",
    )
    arms = ("F2",) if len(receipts) == 1 else capture.ARMS
    sample = texts(pilot, primary, base_dir)
    meta = [m for m, _ in sample]
    tokens = np.asarray([x for _, x in sample])
    old, raw = old_inputs(sample, archive, overlay)
    earlier, reference, control = grade(
        meta, tokens, dict(native=raw["F2"], pointer_off=raw["F2_off"]), raw["Qwen"]
    )
    require(
        reference == old["results"]
        and all(old["audit"][k] == v for k, v in control.items()),
        "historical panel disagrees",
    )
    readers = {}
    scores = {}
    for arm, pin, receipt in zip(arms, boundaries, receipts, strict=True):
        header = capture.config(arm, step, pin)
        results = capture.recover(
            sample, archive / f"shared-stage-{arm}-{step}", header, receipt
        )
        require(results[2] == receipt, "unexpected replay")
        rates, summary, audit = grade(meta, tokens, results[0], raw["Qwen"])
        require(audit["coverage"] == control["coverage"], "lexical membership changed")
        readers[arm] = dict(
            header=header,
            receipt=receipt,
            **individual(arm, reference, summary, results, earlier, rates, audit),
        )
        scores[arm] = rates
    return dict(
        split="development",
        panel=PANEL,
        step=step,
        documents=16,
        targets=4096,
        bytes=sum(paired.BYTES.values()),
        draws=10000,
        seed=42,
        method="equal-domain-ratio-of-sums",
        units="bits per UTF-8 target byte",
        primary="F2.gap.base",
        reference="Qwen3.5-4B",
        old=OLD,
        analysis=sha(Path(__file__)),
        qwen=reference["scores"]["Qwen"],
        readers=readers,
        differences=cross(scores) if len(arms) == 4 else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("pilot", "primary", "base-dir", "archive", "overlay"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--step", type=int, choices=capture.STEPS, required=True)
    for k in ("boundaries", "receipts"):
        parser.add_argument("--" + k, nargs="+", required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(parser.parse_args())),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )
