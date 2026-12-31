"""Compare frozen second reads using only case-free step 8834 results."""

from hashlib import sha256
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/icml2027/cycle-four"
SOURCE = "61b675667831d2ecfe6c1550a0fe88b85f3b033c9a8db14d885dc8aad9744e79"
PINS = {
    "F2": "2cae7a0ce3dbaf36c2b026cf07344cba12db187eabd9a350be296a81c62d93b0",
    "H2": "cef607c0f96a9224d47e97222c5609ab49a99d43d61bcf209b05de2546b9fbee",
}
MODES = ("live", "state_only", "bias_only", "neither")
ADDITIONAL = ("no_alignment", "no_memory", "no_pointer", "forced")
TEXT = ("short", "shuffled", *MODES, *(k + "_no_pointer" for k in MODES))


def check(test):
    if not test:
        raise ValueError("Inconsistent fixed-weight evidence")


def valid_number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate(row):
    check(
        row.keys()
        == {
            "candidate",
            "control",
            "documents",
            "draws",
            "estimate",
            "ci95",
            "positive_seeds",
            "strata",
            "by_seed",
        }
    )
    check((row["documents"], row["strata"], row["draws"]) == (236, 4, 10000))
    for p in (row, row["candidate"], row["control"]):
        lo, hi = p["ci95"]
        v = p["estimate"]
        check(all(map(valid_number, (lo, v, hi))) and lo <= v <= hi)
        if p is not row:
            check(set(p) == {"estimate", "ci95"} and lo > 0)
    v = row["estimate"]
    check(
        row["by_seed"] == [v]
        and type(row["positive_seeds"]) is int
        and row["positive_seeds"] == int(v > 0)
    )
    check(
        abs(v - (1 - row["candidate"]["estimate"] / row["control"]["estimate"])) < 1e-12
    )


def reconcile(d, arm):
    g = d["live_gain"]
    check(arm in PINS and d["arm"] == arm and d["step"] == 8834 and d["seed"] == 42)
    check(
        d["precision"] == "cpu-bf16"
        and d["split"] == "development"
        and d["promotion"] is False
    )
    check(d["documents"] == 236 and set(g) == set(TEXT) - {"live"})
    check(set(d["retrieval"]) == {"english", "chinese"})
    for counts in d["retrieval"].values():
        check(
            counts.keys() == {"exact", "n", "live_gpu_disagreements"}
            and counts["n"] == 20
        )
        check(
            counts["live_gpu_disagreements"] == 0
            and set(counts["exact"]) == set(MODES + ADDITIONAL)
        )
        check(all(type(v) is int and 0 <= v <= 20 for v in counts["exact"].values()))
    for row in g.values():
        validate(row)
        check(row["candidate"] == g["neither"]["candidate"])
    for key, candidate, control in (
        ("state_gain_without_pointer", "live_no_pointer", "neither_no_pointer"),
        ("bias_gain_at_first_state", "bias_only", "neither"),
        ("state_gain_at_first_bias", "state_only", "neither"),
    ):
        row = d[key]
        validate(row)
        check(
            row["candidate"] == g[candidate]["control"]
            and row["control"] == g[control]["control"]
        )
    check(g["live_no_pointer"] == g["state_only_no_pointer"])
    check(g["bias_only_no_pointer"] == g["neither_no_pointer"])
    return {
        "Both corrections": g["neither"],
        "State at original bias": d["state_gain_at_first_bias"],
        "State at corrected bias": g["bias_only"],
        "Bias at original state": d["bias_gain_at_first_state"],
        "Bias at corrected state": g["state_only"],
        "State with pointer disabled": d["state_gain_without_pointer"],
        "Entire pointer": g["live_no_pointer"],
        "16K vs. 4K": g["short"],
        "Intact vs. shuffled": g["shuffled"],
    }


def read():
    script = ROOT / "scripts/icml2027-cycle-four-mechanism.py"
    check(sha256(script.read_bytes()).hexdigest() == SOURCE)
    records = {}
    for arm, pin in PINS.items():
        f = BASE / f"mechanism-{arm}-8834.json"
        check(f.is_file() and not f.is_symlink())
        raw = f.read_bytes()
        check(sha256(raw).hexdigest() == pin)
        records[arm] = json.loads(raw)
    return records


def display(cell):
    lo, hi = cell["ci95"]
    return f"{cell['estimate']*100:+.5f}% [{100*lo:+.5f}, {100*hi:+.5f}]"


def render(records):
    check(records.keys() == PINS.keys())
    effects = {a: reconcile(d, a) for a, d in records.items()}
    lines = [
        "# What changes when we remove the second correction?",
        "",
        "At step 8,834 each two-query reader predicts the same 256 final tokens on 236 development documents. Each row compares two inference paths within a single trained checkpoint. The percentages measure the reduction in mean NLL relative to the named control. Positive values favor adding the component or using the intact 16K input.",
        "",
        "| Intervention | F2 gain [95% interval] | H2 gain [95% interval] |",
        "|---|---:|---:|",
    ]
    for k in effects["F2"]:
        lines.append(
            f"| {k} | {display(effects['F2'][k])} | {display(effects['H2'][k])} |"
        )
    lines += [
        "",
        "## Absolute language losses and exact answers",
        "",
        "NLL is in nats per target. The eight exact counts use a separate panel of 20 English and 20 Chinese repeated spans per reader. Removing both corrections leaves the first state and its pointer active. Pointer removal disables all copying.",
        "",
        "| Reader | Live NLL | Neither correction | No pointer | Live exact | State only | Bias only | Neither | No memory | No pointer | No alignment | Forced pages |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, d in records.items():
        g = d["live_gain"]
        nll = [
            g["neither"]["candidate"],
            g["neither"]["control"],
            g["live_no_pointer"]["control"],
        ]
        exact = [
            sum(z["exact"][key] for z in d["retrieval"].values())
            for key in (*MODES, "no_memory", "no_pointer", "no_alignment", "forced")
        ]
        losses = [f"{cell['estimate']:.6f}" for cell in nll]
        lines.append("| " + " | ".join([arm, *losses, *map(str, exact)]) + " |")
    lines += [
        "",
        "The [intervention](../../../scripts/icml2027-cycle-four-mechanism.py) swaps the predictive state and copy bias independently. An original component comes from the one-query path through the same weights. A corrected component comes from the full two-query path. The bias cannot affect the base distribution once the pointer is disabled. The state can still influence the pointer through the decoder. The shuffle permutes 128-token blocks before the final 4,096 positions.",
        "",
        "Intervals use 10,000 paired draws of 59 documents per domain in English, Chinese, math and QA. They are conditional on training seed 42, with no adjustment for multiple comparisons. The two model columns give separate within-checkpoint estimates. A difference between columns would require its own paired interval. The CPU BF16 live retrieval outcomes agreed with the original GPU records in both languages for both readers.",
        "",
        "[F2 record](../../../results/icml2027/cycle-four/mechanism-F2-8834.json) · [H2 record](../../../results/icml2027/cycle-four/mechanism-H2-8834.json) · [Verifier](mechanism.py)",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(read()), end="")
