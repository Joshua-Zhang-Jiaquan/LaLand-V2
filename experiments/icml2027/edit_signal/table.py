"""Render only the three pinned anonymous signal summaries."""

from argparse import ArgumentParser
from pathlib import Path

from .summary import POINTS, read, verify

TITLES = {"plain": "Plain P2", "product": "P2 Product", "scaled": "P2 Product with scaled contrast"}
POINT = dict(historical="Selected pages", edited="Edited slots", exact="Exact read",
             comparison="Product before projection", condition="Condition",
             velocity1="First velocity", velocity2="Second velocity", correction="Correction",
             plan="Corrected plan", hidden="Decoder hidden", logits="96 logits", margin="Answer gap")


def _measure(row, field):
    ratio = row[field+"_ratio"]
    relative = "—" if ratio is None else f"{ratio:.3g}"
    return f"{row[field]:.4g} ({relative})"


def render(data):
    verify(data)
    records = data["records"]
    lines = [
        "# Two remote edits through the P2 reader", "",
        "[Protocol](DESIGN.md) · [Reproduction](README.md) · [Aggregate](result.json)", "",
        "**None of the three fitted readers obtained four strict signs on any of the "
        "24 generated backgrounds.** The comparison follows earlier failures. Each fit "
        "started from the same weights and used 192 updates at seed 42. All measurements "
        "use the same 640-token histories, one CPU thread and no copy head.", "",
        "## Answer gap", "",
        "The gap is logit 91 minus logit 90. For assignments 00, 01, 10, 11, the signed "
        "interaction adds the first and fourth gaps, subtracts the middle two and divides "
        "by four. Positive favors the equality rule. Spread is the population standard "
        "deviation within a quartet. Both columns report medians over backgrounds. Strict "
        "requires four correct binary signs, with ties counted as failures. This check "
        "does not guarantee a correct choice over all 96 tokens.", "",
        "| Reader | Stage | Signed interaction | Gap spread | Strict /24 |",
        "|---|---|---:|---:|---:|",
    ]
    for name, title in TITLES.items():
        for stage in ("initial", "final"):
            p = records[name][stage]
            lines.append(f"| {title} | {stage} | {p['signed']:+.6g} | {p['spread']:.6g} | {p['strict']} |")
    lines.extend(["", "## Where the representation changes", "",
                  "Total is activation RMS. Main combines both single-edit effects in quadrature. "
                  "Joint measures the magnitude of their interaction, so its sign is lost. "
                  "Parentheses show the median fraction of total RMS. A dash means at least "
                  "one background had zero total. Each column takes its own median. Dividing "
                  "the displayed medians or adding their squares need not recover another column.", "",
                  "Selected pages include all 32 historical slots. Edited slots include only "
                  "their two final positions. Every query-dependent measurement uses the first "
                  "answer slot. Product adds a comparison of the pooled page vectors. Scaled "
                  "changes the training objective and retains the same inference model."])
    for name, title in TITLES.items():
        lines.extend(["", f"### {title}", "",
                      "| Point | Initial total | Main (fraction) | Joint (fraction) | Fitted total | Main (fraction) | Joint (fraction) |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for key in POINTS:
            if name == "plain" and key == "comparison":
                continue
            cells = [POINT[key]]
            for stage in ("initial", "final"):
                row = records[name][stage]["median"][key]
                cells.extend([f"{row['total']:.4g}", _measure(row, "main"), _measure(row, "joint")])
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Interpretation limits", "",
                  "The local writer sees at most 255 preceding tokens. Each edit is at the end "
                  "of a selected page, so only two of 32 historical slots change. Averaging "
                  "over all slots reduces main RMS fourfold by construction. The capture "
                  "uses FP32 activations and FP64 contrasts. Tiny interactions can reflect "
                  "rounding. A small intermediate signal can be amplified later.", "",
                  "The capture checked the fitted weights, objectives, page selections, repeated "
                  "condition and instrumented logits. This report binds those summaries and checks "
                  "aggregate consistency. Medians cannot reconstruct individual responses, show "
                  "causal necessity or support claims about language quality and longer contexts."])
    return "\n".join(lines) + "\n"


def report(path, pin):
    return render(read(path, pin)) + f"\nAggregate SHA-256 `{pin}`\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(report(args.path, args.sha256), end="")
