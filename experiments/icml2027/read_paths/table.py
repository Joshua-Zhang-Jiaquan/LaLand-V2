"""Render only the predeclared linear and secondary second-query estimates."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = "6750ecb1c1313f1876c15a289a9aec68f5807a43026f98902462a4656c2a2985"


def effect(row):
    def fmt(x):
        return format(x * 1_000_000, "+.1f").replace("-", "−")

    lo, hi = row["ci95"]
    return f'{fmt(row["mean"])} [{fmt(lo)}, {fmt(hi)}]'


END = "1db77ccfe9f8798c56855763a6e57b354df5a8776eff276c18fe495010c91ea7"
CHANGE = "e7afaccdd39ca6926a7129aecce66ffc2489c9dd8032c7c7a41c92b1006bb4bc"


def results(step=8954):
    expected = {8954: EXPECTED, 10882: END}[step]
    path = HERE / f"evidence/step-{step}.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("unreviewed input")
    report = json.loads(raw)
    body = report["results"]
    if body["linear_length_criterion_met"] is not False or body["pairs"] != 55:
        raise ValueError("changed decision or population")
    return render(
        body["attribution"], f"Step {step:,} on continuous training histories"
    )


def render(scores, title):
    out = [
        "## " + title,
        "",
        "Each cell is a reduction in NLL in **millionths of a nat per target** "
        "with a paired 95% interval. Positive values favor enabling the component. "
        "The final column uses paired changes on the same targets. The first row is primary.",
        "",
        "| F2 intervention | 16K | 65K | 65K minus 16K |",
        "|---|---:|---:|---:|",
    ]
    for title, key, mode, group in [
        ("Linear share", "linear", "live", "all"),
        ("Sparse share", "sparse", "live", "all"),
        ("Pointer share", "pointer", "live", "all"),
        ("All three corrections", "total", "live", "all"),
        ("Add linear last", "without_linear", "live", "all"),
        ("Add sparse last", "without_sparse", "live", "all"),
        ("Add pointer last", "without_pointer", "live", "all"),
        ("All three at block starts", "total", "live", "first"),
        ("All three after block starts", "total", "live", "later"),
        ("All three with copying off", "total", "off", "all"),
    ]:
        cells = [
            effect(scores[f"{mode}_{n}"][group][key])
            for n in ("16384", "65536", "extra")
        ]
        out.append("| " + " | ".join([title, *cells]) + " |")
    return "\n".join(out)


def endpoint():
    raw = (HERE / "evidence/change-10882.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHANGE:
        raise ValueError("wrong paired change")
    v = json.loads(raw)
    if v["studies"] != [EXPECTED, END] or v["steps"] != [8954, 10882]:
        raise ValueError("different checkpoints")
    return "\n\n".join(
        [
            "# Contribution of the second query at the end of 65K training",
            "[Interpretation](RESULTS.md) · [Earlier measurement](evidence/step-8954.json) · [Later measurement](evidence/step-10882.json) · [Paired change](evidence/change-10882.json)",
            results(10882),
            render(v["change"], "Step 10,882 minus step 8,954"),
            "The second table subtracts the earlier intervention effect from the later effect before drawing paired intervals. Increasing the context from 16K to 65K is a separate comparison, shown in the right column.",
        ]
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--endpoint", action="store_true")
    print(endpoint() if p.parse_args().endpoint else results())
