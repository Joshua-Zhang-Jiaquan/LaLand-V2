"""Rebuild the local state intervention from paired, case-free evidence."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SCREENS = REPO / "results/icml2027/screens"
SOURCES = {
    "s21-loop-generation.json": "e9f426744cc0a466a01408dd92713496dd8caf6f7fa6e7a057cc9f711993fb7b",
    "s21-loop-transitions.json": "34536bec68c17ef591aafb1bd31a9a37529e3df1534d5b3d342af1553304e135",
}
ARMS = {"bypass": "Bypass", "project": "Projection", "one": "One update", "two": "Two updates"}
TEX = ROOT / "results/loop_effect.tex"


def need(ok):
    if not ok:
        raise ValueError("inconsistent loop intervention")


def load():
    sys.path.insert(0, str(REPO / "experiments/icml2027"))
    try:
        from loop_results import generation

        generation.published()
    finally:
        sys.path.pop(0)
    data = {}
    for name, pin in SOURCES.items():
        raw = (SCREENS / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[name] = json.loads(raw)
    return data


def contrast(cell, name):
    x, y = name.split("_minus_")
    losses = cell["loss"]
    entry = losses["contrasts"][name]
    d = entry["estimate"]
    a, b = entry["ci95"]
    need(
        math.isclose(
            d,
            losses["arms"][x]["estimate"] - losses["arms"][y]["estimate"],
            abs_tol=1e-10,
        )
        and a <= d <= b
        and (b < 0 if name == "project_minus_bypass" else a < 0 < b)
    )
    return rf"\({d:+.6f}\;[{a:.6f},{b:.6f}]\)"


def counts(cell, arm):
    n = cell["queries"]
    c = [cell[k]["arms"][arm]["estimate"] * n for k in ("first", "exact")]
    need(all(x == round(x) and 0 <= x <= n for x in c))
    return tuple(map(int, c))


def render(d):
    data = d["s21-loop-generation.json"]["results"]
    paired = d["s21-loop-transitions.json"]["groups"]
    linked = data["linked"]["overall"]
    intact, removed = (data["single"][k]["overall"] for k in ("intact", "removed"))
    groups = {"linked": linked, "intact": intact, "removed": removed}
    total = sum(v["queries"] for v in groups.values())
    need(
        total == 592
        and linked["queries"] == 512
        and linked["tokens"] == 1999
        and linked["documents"] == 32
        and removed["queries"] == intact["queries"] == 40
        and all(counts(removed, a) == (0, 0) for a in ARMS)
        and all(counts(linked, a)[1] == 242 for a in ARMS)
        and counts(intact, "bypass")[1] == 4
        and counts(intact, "project")[1] == 6
    )
    for label, cell in groups.items():
        for flag in ("first", "exact"):
            for diff in ("one_minus_project", "two_minus_one", "two_minus_project"):
                v = paired[label][flag][diff]
                need(v == {"gains": 0, "losses": 0, "ties": cell["queries"]})
                x, y = diff.split("_minus_")
                need(counts(cell, x) == counts(cell, y))
    lines = []
    for arm, text in ARMS.items():
        first, exact = counts(linked, arm)
        initial, solved = counts(intact, arm)
        loss, key = (g["loss"]["arms"][arm]["estimate"] for g in (linked, intact))
        lines.append(
            rf"{text} & {first} & {exact} & {loss:.6f} & {initial} & {solved} & {key:.6f} \\"
        )
    rows = "\n".join(lines)
    return rf"""\paragraph{{Truncating the trained loop.}}
We took the two-update local model from Table~\ref{{tab:state}}
at step 512 and held its weights fixed. In a CPU BF16 replay we
formed the prefix plan and retrieved pages once at each boundary.
Bypass sends the plan directly to the decoder. Projection adds
a residual computed from the plan and the average of valid
retrieved values. One or two updates refine the same projected
state before the output map. All variants keep the pointer and
the four token reveals.

\begin{{table}}[!ht]
\caption{{Fixed-weight intervention. First and exact count correct
first IDs and complete answers. Loss is causal answer loss in nats
per token with the true preceding IDs. The linked panel has
{linked['tokens']:,} scored tokens in {linked['documents']} documents.}}
\label{{tab:loop-effect}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
& \multicolumn{{3}}{{c}}{{Linked (512)}} & \multicolumn{{3}}{{c}}{{Intact keys (40)}} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
State & First & Exact & Loss & First & Exact & Loss \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\end{{table}}

Most of the change in linked loss in Table~\ref{{tab:loop-effect}}
came from restoring the projection. Its difference from bypass was
{contrast(linked,'project_minus_bypass')} nats per token.
One update relative to projection changed loss by
{contrast(linked,'one_minus_project')}, and the second
relative to the first by {contrast(linked,'two_minus_one')}.
Neither update flipped a first-ID or exact-answer correctness
flag on any of the {total} presentations, including 40 with the key
removed. No variant solved a removed key. Wrong answers could
still differ. These interventions leave the effects of training
with fewer updates unresolved.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
