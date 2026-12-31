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


def results():
    path = HERE / "evidence/step-8954.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("unreviewed input")
    report = json.loads(raw)
    body = report["results"]
    if body["linear_length_criterion_met"] is not False or body["pairs"] != 55:
        raise ValueError("changed decision or population")
    scores = body["attribution"]
    out = [
        "## Step 8,954 on continuous training histories",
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


if __name__ == "__main__":
    print(results())
