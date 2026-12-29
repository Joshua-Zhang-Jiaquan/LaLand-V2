"""Visualize paired development-only losses and the per-domain guardrail."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from ops.controller import read
from campaign.matrix import check_objective
from .objectives import DESIGN


def plot(directory):
    s = read(directory / "objectives.json")
    winner = check_objective(s)
    plt.rcParams.update(
        {
            "svg.hashsalt": "laland-icml-2027",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelcolor": "#253949",
            "xtick.color": "#30455C",
            "ytick.color": "#30455C",
            "text.color": "#1C3348",
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(11, 3.95), gridspec_kw={"width_ratios": [1.12, 1.12, 1.4]}
    )
    fig.subplots_adjust(left=0.100, right=0.98, wspace=0.26, bottom=0.225, top=0.73)
    fig.text(0.015, 0.923, "Which loss terms help at equal exposure?", weight="bold", fontsize=15)
    fig.text(
        0.015,
        0.853,
        "512 updates  ·  268.4M positions per run  ·  one seed  ·  development only",
        fontsize=10,
    )
    names = list(DESIGN)
    for j, (key, title) in enumerate(
        [("block_start_nll", "Text block starts"), ("linked_first_nll", "Single-key first token")]
    ):
        ax = axes[j]
        ax.set_title(title, loc="left", fontsize=10, weight="bold")
        ax.axvline(0, color="#758494", linewidth=0.9, linestyle=(0, (3, 3)))
        for i, name in enumerate(names):
            if i:
                x = s["contrasts"][name + "_minus_a0r0"][key]
                v = x["estimate"]
                lo, hi = x["ci95"]
            else:
                v = lo = hi = 0
            c = (
                "#006D68"
                if name == winner
                else ("#405B78" if s["arms"][name]["eligible"] else "#AB4935")
            )
            ax.plot([lo, hi], [i, i], lw=1.5, color=c, solid_capstyle="round")
            ax.scatter(v, i, s=34, marker="D" if name == winner else "o", color=c, zorder=4)
        ax.set_xlabel("Δ NLL (nats)   ·   lower is better", fontsize=8)
    ax = axes[2]
    ax.set_title("4K masked CE change by domain", loc="left", fontsize=10, weight="bold")
    ax.axvline(0, color="#758494", linewidth=0.8)
    ax.axvline(0.02, color="#B04D35", linewidth=1, ls="--")
    for j, (domain, tag, c) in enumerate(
        zip(
            ("english", "chinese", "math", "qa"),
            ("EN", "ZH", "Math", "QA"),
            ("#1B4D83", "#148071", "#A14A27", "#644392"),
            strict=True,
        )
    ):
        ax.scatter(
            [s["arms"][k]["short_relative"][domain] for k in names],
            [i + (j - 1.5) * 0.14 for i in range(6)],
            marker=("o", "D", "s", "^")[j],
            s=20,
            color=c,
            label=tag,
        )
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        frameon=False,
        ncols=4,
        handletextpad=0.2,
        columnspacing=0.6,
        fontsize=8,
    )
    for j, ax in enumerate(axes):
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#BCC8D1")
        ax.set_ylim(5.55, -0.55)
        ax.set_yticks(range(6), names if j == 0 else [""] * 6)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E7EC", linewidth=0.8)
    fig.text(
        0.015,
        0.039,
        "First two panels show paired 95% document intervals vs a0r0. The diamond marks the selected recipe. The dashed red line marks the 2% limit.",
        fontsize=8.5,
    )
    fig.savefig(directory / "objective.svg", metadata={"Date": None})
    svg = directory / "objective.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    plot(cli.parse_args().root)
