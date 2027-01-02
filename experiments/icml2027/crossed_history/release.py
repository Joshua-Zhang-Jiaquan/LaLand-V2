"""Render the registered comparison and two missing-feature sensitivity checks."""

import argparse
from pathlib import Path

from crossed_history_plot import html, svg
from . import cost, render
from .verify import ROOT, STATES, check, read


def sensitivity(x, tables):
    arms = x["outcomes"]
    labels = dict(zero="0", mid="½", one="1")
    out = ["# What changes when a candidate has no local semantic key?", "",
           "[Frozen exception](MISSING.md) · [Support counts and mass](WORK.md) · "
           "[Primary comparisons](PRIMARY.md)", "",
           "The primary rule uses ½ for the unavailable share. The two extremes modify "
           "that feature on exactly the same remainder entries. All three preserve zero "
           "semantic mass for words supported only by the older lexical history. "
           "Each rule has its own complete family of 12 paired tests.", "",
           "| Missing share | Reader | Nats per target | Greedy hits | Accuracy | "
           "Change in loss vs ½ | Net correct vs ½ |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for k in STATES:
        for p in ("RL", "AL"):
            r, ref = tables[k][p], tables["mid"][p]
            out.append(f'| {labels[k]} | {p} | {r["mean"]:.8f} | {r["correct"]:,} | '
                       f'{r["correct"]/16384:.3%} | {r["mean"]-ref["mean"]:+.8f} | '
                       f'{r["correct"]-ref["correct"]:+d} |')
    out += ["", "All other path means and hit counts matched exactly. The simultaneous "
            "bounds may move even for an unchanged mean because the maximum over the "
            "comparison family is recomputed.", "",
            "| Check | Zero | Midpoint | One |", "|---|---|---|---|"]
    for name, label in [("local_history", "Older words improve the local reader"),
                        ("retains_full", "Local gap to full below 0.05"),
                        ("archive", "Archived keys improve over local"),
                        ("alignment", "Aligned archive beats local and rotated"),
                        ("beyond_lexical", "Local reader improves on the shared lexical gate")]:
        out.append("| "+label+" | "+" | ".join("Yes" if arms[k]["checks"][name] else "No"
                                               for k in STATES)+" |")
    out += ["", ("The five decisions agreed across the three conventions." if x["stable_decisions"]
                 else "At least one decision changed across conventions. Withhold a robustness claim."),
            "The endpoints need not bound intermediate responses. These results do not "
            "authorize choosing a preferred convention after seeing performance.", "",
            "[All comparisons at zero](ZERO.md) · [All at one](ONE.md)", "",
            "## Verification", "",
            "The same 64 histories contributed 256 labels each. We replayed 64 original "
            "measurements and seven altered suffixes. Changes at seven cutoffs were checked "
            "on 13 forecast distributions through the altered position. The maximum absolute "
            f'prefix differences were {x["controls"]["prefix_forecast"]:.3g} in log forecasts '
            f'and {x["controls"]["prefix_loss"]:.3g} in losses before each alteration. '
            "These checks are confined to the designated sentinel document.", "",
            "| Missing share | Critical value | Largest discrepancy in independent replay |",
            "|---|---:|---:|"]
    for k in STATES:
        out.append(f'| {labels[k]} | {arms[k]["critical"]:.8f} | {x["independent"][k]["maximum"]:.3g} |')
    out += ["", "The private check used bootstrap multiplicities to recalculate the mean, "
            "standard error, percentile bounds and simultaneous bands. The released "
            "summary allows reconciliation of the aggregate tables and checks. It contains "
            "no individual predictions or resampling vectors."]
    return "\n".join(out)+"\n"


def pages(x):
    tables = check(x)
    s = x["outcomes"]
    return {"PRIMARY.md": render(s["mid"]), "ZERO.md": render(s["zero"]),
            "ONE.md": render(s["one"]), "WORK.md": cost.render(x["work"]),
            "SENSITIVITY.md": sensitivity(x, tables), "comparison.svg": svg(s["mid"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the six files next to result.json")
    parser.add_argument("--html", type=Path, help="optional offline chart to create outside the source tree")
    args = parser.parse_args()
    x = read()
    for key, content in pages(x).items():
        dest = ROOT/key
        if args.write:
            dest.write_text(content, encoding="utf-8")
        if dest.read_bytes() != content.encode():
            raise ValueError("render mismatch in "+key)
    if args.html is not None:
        with args.html.open("x", encoding="utf-8") as f:
            f.write(html(x["outcomes"]["mid"]))
    print("verified all 3 families and 6 files")


if __name__ == "__main__":
    main()
