"""Rebuild the local state intervention from paired, case-free evidence."""

from argparse import ArgumentParser
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SCREENS = REPO / "results/icml2027/screens"
TEXT = "s21-loop-text.json"
SOURCES = {
    "s21-loop-generation.json": "e9f426744cc0a466a01408dd92713496dd8caf6f7fa6e7a057cc9f711993fb7b",
    "s21-loop-transitions.json": "34536bec68c17ef591aafb1bd31a9a37529e3df1534d5b3d342af1553304e135",
    TEXT: "08fd4f6249562f3f82fc5302e40490dd96af3c7c7f3c2af974d6bd139027aaa7",
}
ARMS = {"bypass": "Bypass", "project": "Projection", "one": "One update", "two": "Two updates"}
RMS = {"bypass": "plan_rms", "project": "project_rms", "one": "first_rms", "two": "second_rms"}
TEX = ROOT / "results/loop_effect.tex"


def need(ok):
    if not ok:
        raise ValueError("inconsistent loop intervention")


def validators():
    sys.path.insert(0, str(REPO / "experiments/icml2027"))
    try:
        from loop_results import generation, text

        return generation, text
    finally:
        sys.path.pop(0)


def load():
    generation, text = validators()
    generation.published()
    data = {
        name: generation.read(SCREENS / name, pin) for name, pin in SOURCES.items() if name != TEXT
    }
    data[TEXT] = text.published(SOURCES[TEXT])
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


def interval(record, digits=8):
    x = record["estimate"]
    lo, hi = record["ci95"]
    return rf"\({x:+.{digits}f}\;[{lo:+.{digits}f},{hi:+.{digits}f}]\)"


def render_text(report):
    _, text = validators()
    need(text.verify(report) == "unresolved")
    r = report["results"]
    short, full = (r["lengths"][n]["overall"] for n in ("4096", "16384"))
    diff = r["short_minus_full"]["overall"]
    primary = full["loss"]["contrasts"]["two_minus_one"]
    first = full["first"]["contrasts"]["project_minus_bypass"]
    domains = r["lengths"]["16384"]["domains"]
    for cell in (full, *domains.values(), diff):
        lo, hi = cell["loss"]["contrasts"]["two_minus_one"]["ci95"]
        need(lo < 0 < hi)
    need(first["ci95"][0] > 0 and first["estimate"] > 0)
    lines = []
    for arm, label in ARMS.items():
        short_loss, full_loss, shift = (
            cell["loss"]["arms"][arm]["estimate"] for cell in (short, full, diff)
        )
        first_loss = full["first"]["arms"][arm]["estimate"]
        size = full["rms"][RMS[arm]]["estimate"]
        lines.append(
            rf"{label} & {short_loss:.9f} & {full_loss:.9f} & \({shift:+.8f}\)"
            rf" & {first_loss:.5f} & {size:.5f} \\"
        )
    rows = "\n".join(lines)
    return rf"""
\paragraph{{Marginal effect on ordinary text.}}
Table~\ref{{tab:loop-text}} uses the same 256 suffix tokens per
document at both lengths. We scored {full['tokens']:,} tokens across
{full['documents']} development documents, 64 each in English, Chinese,
mathematics and QA. We formed paired 95\% percentile intervals from
{r['draws']:,} resamples of documents within domains.

\begin{{table}}[!ht]
\caption{{At each length all four plans share weights and retrieved pages.
Causal loss is in nats per token. First is mean loss on the eight
block-initial tokens per document at 16K. The last column gives the
root mean square (RMS) of the 16K bypass plan, then of each change
in decoder input from the previous row. We average block RMS values
over blocks and documents.}}
\label{{tab:loop-text}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{lrrrrr}}
\toprule
State & 4K loss & 16K loss & 4K minus 16K & First & RMS \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\end{{table}}

The registered primary contrast, two updates minus one at 16K,
was {interval(primary)} nats per token. Its direction remains
unresolved overall and in each domain. The corresponding change in
4K minus 16K loss was {interval(diff['loss']['contrasts']['two_minus_one'])}.
Restoring the projection raised first-slot loss at 16K by
{interval(first, 5)}. RMS measures the size of a change and cannot
establish its value for prediction.

Section~\ref{{sec:reuse}} compares separately trained depths at equal
exposure and finds lower 16K loss after training with two updates.
The primary comparison here adds one inference update to a frozen
model trained with two. It cannot explain the training gain or
measure how that gain varies across training seeds.
"""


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
    answers = rf"""\paragraph{{Truncating the trained loop.}}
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
still differ.
"""
    return answers + render_text(d[TEXT])


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
