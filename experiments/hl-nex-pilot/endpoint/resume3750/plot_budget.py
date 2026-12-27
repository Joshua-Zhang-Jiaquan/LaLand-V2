"""Render the two budget comparisons using only the published aggregates."""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
timing = json.loads((root / "paired3815.json").read_text())["costs"]
mpl.rcParams.update({"svg.hashsalt": "laland3815", "text.color": "#172c45", "font.size": 10})
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.25), sharey=True)
fig.subplots_adjust(left=0.085, right=0.98, bottom=0.20, top=0.79, wspace=0.09)
fig.text(0.046, 0.91, "Nex-N3   /   Development cross-entropy", fontsize=16, weight="bold")
for axis, title in [(left, "Same training schedule"), (right, "Measured training cost")]:
    axis.set_title(title, fontsize=12, loc="left", pad=10)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=7, colors="#43576e")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dce5eb", linewidth=0.7)
for name, label, color, marker in [
    ("hl", "Iterative H/L", "#b44212", "o"),
    ("low", "L-only", "#00697d", "x"),
]:
    for axis, key in [(left, "step"), (right, "gpu_hours")]:
        axis.plot(
            [x[key] for x in timing[name]],
            [x["ce"] for x in timing[name]],
            color=color, marker=marker, linewidth=1.8, label=label,
            markersize=7 if name == "hl" else 5, markerfacecolor="white", markeredgewidth=1.6,
        )
left.set_xticks([1000, 1750, 2500, 3250, 3815])
left.set_ylabel("Macro CE  ·  lower is better", labelpad=10)
left.set_xlabel("Update", labelpad=9)
right.set_xlabel("H100-hours after step 954", labelpad=9)
right.set_xticks([0, 25, 50, 75, 100])
cap = timing["low"][-1]["gpu_hours"]
right.axvline(cap, color="#5c6c84", ls="--", zorder=0, lw=1)
right.text(cap - 2, 4.235, f"{cap:.2f} h", ha="right", color="#43576e")
fig.legend(*left.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.98, 0.985),
           ncol=2, frameon=False)
fig.savefig(root / "budget.svg", metadata={"Date": None})
svg = root / "budget.svg"
svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
