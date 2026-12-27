"""Plot same-target effects in CE from the public context summary."""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
scores = json.loads((root / "results.json").read_text())["ce"]
mpl.rcParams.update({"svg.hashsalt": "nex-context", "text.color": "#192d43", "font.size": 10})
fig, ax = plt.subplots(figsize=(9.6, 3.65))
fig.subplots_adjust(left=0.112, right=0.97, top=0.75, bottom=0.19)
fig.text(0.038, 0.90, "How much did longer context help?", fontsize=16, weight="bold")
fig.text(0.038, 0.81, "4K CE minus 16K CE on the same final 256 tokens per document", fontsize=11)
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=8, colors="#43576e")
ax.set_axisbelow(True)
ax.grid(axis="x", color="#dce5eb", linewidth=0.7)
ax.axvline(0, color="#687a89", linewidth=1.15)
domains = ["english", "chinese", "math", "qa"]
for name, label, color, shift, marker in [
    ("low", "L-only", "#00697d", 0.14, "o"),
    ("hl", "Iterative H/L", "#b44212", -0.14, "D"),
]:
    for i, domain in enumerate(domains):
        result = scores[name][domain]
        x = result["4096"] - result["16384"]
        y = 3 - i + shift
        ax.plot([0, x], [y, y], color=color, lw=1.8)
        ax.plot(x, y, marker, color=color, label=label if i == 0 else None, markersize=6)
        tx = x + (0.0005 if x >= 0 else -0.0005)
        ax.text(
            tx,
            y,
            f"{x:+.4f}",
            color=color,
            ha="left" if x >= 0 else "right",
            va="center",
            fontsize=9,
        )
ax.set_xlim(-0.0065, 0.030)
ax.set_ylim(-0.52, 3.46)
ax.set_yticks(range(4), ["QA", "Math", "Chinese", "English"])
fig.legend(
    *ax.get_legend_handles_labels(),
    loc="upper right",
    bbox_to_anchor=(0.98, 0.993),
    ncol=2,
    frameon=False,
)
fig.text(
    0.038,
    0.032,
    "Positive values favor 16K. Each row represents one development document.",
    color="#43576e",
)
svg = root / "context.svg"
fig.savefig(svg, metadata={"Date": None})
svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
