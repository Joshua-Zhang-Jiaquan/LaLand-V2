"""Regenerate the two fixed 65K training measurements with standard Python."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "evidence"
PINS = {
    "step-8954.json": "579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073",
    "step-10882.json": "3a8fc155c85a1c7014b1f7b41f6f617746ec3202f525650fe490093dc5f996ee",
    "change-10882.json": "85547e4dccfc9cb6cafda8d948240307d15b89e0ebae3386edd1f499a047f1f3",
    "independent-10882.json": "5de8919891d13da139e3d92687e64e84095b0fc3507404e430357ac683e37b55",
}


def load(path):
    data = (ROOT / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[path]:
        raise ValueError("changed measurement")
    return json.loads(data)


def fmt(x):
    low, high = x["ci95"]
    return f"{x['mean']:+.5f} [{low:+.5f}, {high:+.5f}]"


def main():
    first, last = [load(f"step-{n}.json") for n in (8954, 10882)]
    delta = load("change-10882.json")
    audit = load("independent-10882.json")
    if (
        delta["reports"] != [PINS[f"step-{n}.json"] for n in (8954, 10882)]
        or audit["intervals"] != 216
        or audit["aggregate"] != delta["reports"][-1]
        or audit["max_abs"] >= 1e-10
    ):
        raise ValueError("mismatched summaries")
    print("# Continuous training histories at the beginning and end of 65K training\n")
    print(
        "[Step 8,954](evidence/step-8954.json) · [Step 10,882](evidence/step-10882.json) · [Paired change](evidence/change-10882.json) · [Independent audit](evidence/independent-10882.json)\n"
    )
    print(
        "Each cell gives nats per target on 110 inputs and a paired 95% interval. The change column reports loss reductions for NLL rows and increases in advantage for all other rows. F2 versus F1 reports F1 minus F2 for loss, then F2 minus F1 for each history effect. Both checkpoints use the same 55 reciprocal pairs.\n"
    )
    print("| Reader | Quantity | 8,954 | 10,882 | Favorable change |")
    print("|---|---|---:|---:|---:|")
    measures = {
        "long": "65K NLL",
        "gain_4": "4K minus 65K",
        "gain_16": "16K minus 65K",
        "identity": "Exchanged minus intact",
    }
    domains = {"en": "English", "zh": "Chinese", "math": "Math", "qa": "QA"}
    for a in ("F2", "F1", "F2_vs_F1"):
        arm = a.replace("_vs_", " vs ")
        for key, label in measures.items():
            early, late = [
                v["results"]["readers"][a]["live"]["all"][key] for v in (first, last)
            ]
            change = delta["results"][a]["live"]["all"][key]
            sign = -1 if a != "F2_vs_F1" and key == "long" else 1
            for field in [None, *domains]:
                old, new, dz = [
                    e["mean"] if field is None else e["by_domain"][field]
                    for e in (early, late, change)
                ]
                if not math.isclose(dz, sign * (new - old), abs_tol=1e-12):
                    raise ValueError("unreconciled change")
            print(f"| {arm} | {label} | {fmt(early)} | {fmt(late)} | {fmt(change)} |")
    print("\n## Domain means at step 10,882\n")
    print(
        "There are 16 pairs apiece for English, math and QA. The Chinese mean relies on seven pairs. The pooled results preserve these proportions.\n"
    )
    print("| Reader | Quantity | English | Chinese | Math | QA |")
    print("|---|---|---:|---:|---:|---:|")
    for a in ("F2", "F1"):
        for key, label in measures.items():
            by = last["results"]["readers"][a]["live"]["all"][key]["by_domain"]
            print(
                f"| {a} | {label} | "
                + " | ".join(f"{by[x]:+.5f}" for x in domains)
                + " |"
            )


if __name__ == "__main__":
    main()
