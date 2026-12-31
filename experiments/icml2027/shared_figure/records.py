"""Reconcile paired comparisons against the fixed public Qwen reference."""

from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SOURCES = {
    "shared_text/paired-8834.json":
        "abc6d0b0d947a2aeadf5dd4b47d177cfc79a67bb86a00963f371591c1c44f620",
    "shared_interruption/paired-9728.json":
        "c6a9436941e478c3ffc02cf7dc67620b8566f0f8c6ab824e546f2ec8f73b4c76",
}
READERS = ("F1", "F2", "H1", "H2")
DOMAINS = ("english", "chinese", "math", "qa")
REF = "Qwen3.5-4B"


def check(ok, error):
    if not ok:
        raise ValueError(error)


def pinned(raw, digest):
    check(sha256(raw).hexdigest() == digest, "Public report digest mismatch")
    return json.loads(raw)


def inputs():
    return tuple(pinned((ROOT / p).read_bytes(), pin) for p, pin in SOURCES.items())


def fields(record, **expected):
    for field, value in expected.items():
        check(type(record.get(field)) is type(value) and record[field] == value,
              f"Unexpected {field}")


def close(a, b):
    check(isclose(a, b, rel_tol=0, abs_tol=1e-12), "Inconsistent paired measurement")


def estimate(record, key):
    value = record[key]
    low, high = record["ci95"]
    check(isfinite(low) and low <= value <= high and isfinite(high),
          "Invalid reported interval")
    return value, low, high


def paired(record, key, expected, signs):
    point = estimate(record, key)
    close(point[0], expected)
    domains = record["by_domain"]
    check(domains.keys() == set(DOMAINS), "Wrong domain roster")
    close(point[0], sum(domains.values()) / 4)
    counts = [record[k] for k in signs]
    check(all(type(n) is int and n >= 0 for n in counts) and sum(counts) == 16,
          "Unreconciled text counts")
    return point


def verify(before, after):
    fields(before, step=8834, split="development")
    fields(after, step=9728, split=before["split"], precision="cpu-bf16",
           version="shared-development-9728-v1", earlier=SOURCES["shared_text/paired-8834.json"],
           panel=before["panel"], reference=before["reference"])
    for report in (before, after["results"]):
        fields(report, documents=16, target_bytes=15312, seed=42, draws=10000,
               method="equal-domain-ratio-of-sums")
        check(report["models"].keys() == {REF, *READERS, *(x+"_off" for x in READERS)},
              "Model roster mismatch")
    check(after["results"]["models"][REF] == before["models"][REF], "Reference changed")
    for receipts in before["receipts"], after["receipts"], after["checkpoint"]:
        check(receipts.keys() == set(READERS) and len(set(receipts.values())) == 4,
              "Missing or duplicated reader evidence")


def records(before, after):
    """Return one row per model. Only the published paired intervals enter the two plots."""
    verify(before, after)
    rows = []
    for model in (REF, *READERS):
        row = dict(model=model, documents=before["documents"], target_bytes=before["target_bytes"],
                   draws=before["draws"], panel=before["panel"], reference=before["reference"])
        gaps = []
        for step, doc in ((8834, before), (9728, after["results"])):
            loss, low, high = estimate(doc["models"][model], "bpb")
            check(low >= 0, "Invalid BPB")
            row[f"bpb_{step}"] = loss
            row[f"bpb_{step}_ci95_low"] = low
            row[f"bpb_{step}_ci95_high"] = high
            if model == REF:
                continue
            gap = doc["differences"][model+"_minus_"+REF]
            gaps.append(gap)
            mean, low, high = paired(gap, "change", loss - doc["models"][REF]["bpb"],
                                     ("higher", "lower"))
            row[f"gap_{step}"] = mean
            row[f"gap_{step}_ci95_low"] = low
            row[f"gap_{step}_ci95_high"] = high
            row[f"above_reference_{step}"] = gap["higher"]
            row[f"below_reference_{step}"] = gap["lower"]
        if model != REF:
            change = after["paired_change"][model+"_gap_change"]
            value, low, high = paired(change, "mean", gaps[1]["change"] - gaps[0]["change"],
                                      ("negative", "positive"))
            close(value, row["bpb_9728"] - row["bpb_8834"])
            for d in DOMAINS:
                close(change["by_domain"][d], gaps[1]["by_domain"][d] - gaps[0]["by_domain"][d])
            row.update(gap_change=value, gap_change_ci95_low=low, gap_change_ci95_high=high,
                       texts_improved=change["negative"], texts_worsened=change["positive"])
        rows.append(row)
    return rows
