"""Regenerate the anonymous paired effect figure from verified aggregate inputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from verify import load_records, ROOT


def draw(source, output):
    data = load_records(source)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "text.color": "#182C36",
            "xtick.color": "#334853",
            "ytick.color": "#182C36",
        }
    )
    fig, ax = plt.subplots(figsize=(3.25, 1.52))
    fig.subplots_adjust(left=0.203, right=0.955, top=0.96, bottom=0.295)
    ax.axvline(0, ls=(0, (3, 2)), color="#526571", lw=0.8)
    for level, suffix, label, color in (
        (2, "a128", "A-128", "#40516A"),
        (1, "b128", "B-128", "#40516A"),
        (0, "b4736", "B-4736", "#006561"),
    ):
        contrast = data["diag-" + suffix]["measurements"]["paired"]["wrong_minus_oracle_nll"]
        x, (lo, hi) = contrast["estimate"], contrast["ci95"]
        assert lo <= x <= hi
        ax.errorbar(
            x, level, xerr=[[x - lo], [hi - x]], color=color, fmt="o",
            markersize=4.4, elinewidth=1.25, capsize=2.6, capthick=1.0, zorder=3,
        )
        ax.text(-0.016, level, label, transform=ax.get_yaxis_transform(),
                ha="right", va="center")
        if level > 0:
            ax.text(0.014, level, f"{x:+.5f}".replace("-", "−"), va="center", color=color)
        else:
            ax.text(x, level + 0.23, f"{x:+.4f}", va="bottom", ha="center", color=color)
    ax.set(xlim=(-0.017, 0.181), ylim=(-0.48, 2.42))
    ax.set_xticks([0, 0.05, 0.1, 0.15], ["0", "0.05", "0.10", "0.15"])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=2, pad=2)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#85919B")
    ax.set_xlabel("Wrong − correct page loss (nats)", labelpad=2.5)
    fig.savefig(output, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)


if __name__ == "__main__":
    draw(ROOT.parents[1] / "results/icml2027/phase-a", ROOT / "results/phase_a.pdf")
