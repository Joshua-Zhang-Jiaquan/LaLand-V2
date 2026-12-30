"""Plot only public aggregate seed-42 data. Run with an offline Matplotlib backend."""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(folder):
    rows = json.loads((folder / "round-a-512.json").read_text())["models"]
    fig, ax = plt.subplots(figsize=(10, 5.7), dpi=144)
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.22, top=0.78)
    navy, muted, blue, gold = "#152b45", "#486173", "#046e86", "#bd4a0c"
    fig.text(
        0.052,
        0.91,
        "Two evolving reads lead on loss, fixed queries lead on recovery",
        weight="bold",
        color=navy,
        fontsize=15,
    )
    fig.text(
        0.052,
        0.85,
        "Round A    /    512 updates at 16K    /    seed 42    /    268.4M positions per model",
        color=muted,
        fontsize=11,
    )
    ax.set(xlim=(6.569, 6.673), ylim=(1, 11), yticks=range(2, 11, 2))
    ax.set_xticks([6.58, 6.60, 6.62, 6.64, 6.66])
    ax.tick_params(length=0, labelsize=10, labelcolor=muted, pad=7)
    ax.set_xlabel("Causal NLL   ·   lower is better", fontsize=11, color=navy, labelpad=9)
    ax.set_ylabel("Net exact answers out of 40", fontsize=11, color=navy, labelpad=9)
    ax.grid(True, color="#dee5e9", lw=0.75)
    ax.spines[:].set_visible(False)
    names = [
        "S30",
        "Projection",
        "One read",
        "Fixed",
        "Feedback",
        "Four reads",
        "Denoising",
        "Teacher",
        "Untied",
    ]
    for arm, r in rows.items():
        index = int(arm[1])
        x = r["full"]
        y = sum(t["net"] for t in r["by_language"].values())
        color = blue if arm == "A4" else gold if arm == "A3" else navy
        ax.scatter(
            x,
            y,
            s=85 if arm in ("A3", "A4") else 49,
            facecolor=color,
            edgecolor="white",
            lw=1,
            zorder=4,
        )
        left = arm in ("A3", "A5", "A7")
        ax.annotate(
            arm + "  " + names[index],
            (x, y),
            xytext=(-9 if left else 9, 0),
            textcoords="offset points",
            ha="right" if left else "left",
            va="center",
            fontsize=9.5,
            color=color,
            weight="bold",
        )
    fig.text(
        0.052,
        0.047,
        "Upper left is better. Training costs differ. No arm reached four net recoveries in both languages.",
        fontsize=9.5,
        color=muted,
    )
    fig.savefig(folder / "round-a.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parents[1] / "results/icml2027/iterative")
