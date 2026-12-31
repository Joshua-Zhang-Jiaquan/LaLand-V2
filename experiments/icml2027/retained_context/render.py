"""Rebuild the 9,728 context figure and its data from aggregate results only."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PIN = "64226a4cd25d60048599e25b0c18880176d633df1d0377a3b8d666e9733c93ae"
ORDER = ("F1", "F2", "H1", "H2")
TERMS = ("progress_short", "progress_long", "change", "final_context")
COLORS = ("#58687d", "#00695b", "#925815", "#a0412b")


def checked():
    payload = (HERE / "evidence/step-9728.json").read_bytes()
    if sha256(payload).hexdigest() != PIN:
        raise ValueError("aggregate changed")
    raw = json.loads(payload)
    if (
        raw["steps"][0] != 8834
        or raw["steps"][-1] != 9728
        or raw["additional_positions"] != 937426944
    ):
        raise ValueError("wrong interval")
    table = raw["results"]["metric"]["nll"]["all"]
    for name in ORDER:
        a = table[name]
        for first, second, key in (
            ("progress_long", "progress_short", "change"),
            ("final_context", "initial_context", "change"),
            ("final_short", "final_long", "final_context"),
            ("initial_short", "initial_long", "initial_context"),
        ):
            if not math.isclose(
                a[first]["mean"] - a[second]["mean"], a[key]["mean"], abs_tol=1e-12
            ):
                raise ValueError("wrong sign")
    return table


def values(rows, out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("reader", "measure", "mean_nats", "lower_95", "upper_95"))
    for k in ORDER:
        for name in TERMS:
            v = rows[k][name]
            writer.writerow([k, name, v["mean"], *v["ci95"]])


def figure(rows, kind):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "retained-context-42",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(12.8, 6.1), dpi=120, facecolor="white")
    ink = "#152c42"
    light = "#51667a"

    def caption(x, y, s, size=11, **kwargs):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            ha="left",
            va="center",
            color=kwargs.pop("color", ink),
            **kwargs,
        )

    caption(
        0.048,
        0.94,
        "LaLand-V2    /    65,536-token training    /    Steps 8,834 to 9,728",
        10.5,
        color="#00695b",
        weight="bold",
    )
    caption(
        0.048,
        0.861,
        "Language loss fell. The value of a longer input is still uncertain.",
        21,
        weight="bold",
    )
    caption(
        0.048,
        0.788,
        "Each reader saw 937.4M more positions. Both input lengths score the same final 256 targets per document.",
        12,
        color=light,
    )
    axes = [
        fig.add_axes([start, 0.264, width, 0.387])
        for start, width in ((0.103, 0.224), (0.423, 0.202), (0.737, 0.209))
    ]
    panels = [
        (
            "Loss reduction",
            "4K and 16K inputs",
            (0.10, 0.205),
            [0.11, 0.14, 0.17, 0.20],
        ),
        (
            "Change in context gain",
            "Increase since step 8,834",
            (-0.005, 0.0185),
            [-0.004, 0, 0.004, 0.008, 0.012, 0.016],
        ),
        (
            "Final context gain",
            "4K loss minus 16K loss",
            (-0.020, 0.015),
            [-0.02, -0.01, 0, 0.01],
        ),
    ]
    for j, (ax, (name, sub, xlim, ticks)) in enumerate(zip(axes, panels, strict=True)):
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.5, 3.5)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [
                ("0" if x == 0 else f"{x:.{3 if j==1 else 2}f}").replace("-", "−")
                for x in ticks
            ],
            fontsize=9.2,
            color=light,
        )
        ax.tick_params(axis="both", length=0, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.75, color="#dfe7ec")
        for y in (0.5, 1.5, 2.5):
            ax.axhline(y, color="#e4eaee", lw=0.7, zorder=0)
        if j:
            ax.axvline(0, color="#6b7f90", lw=1.35, zorder=1)
        pos = ax.get_position().x0
        caption(pos, 0.716, name, 12.3, weight="bold")
        caption(pos, 0.676, sub, 10.2, color=light)
        for i, arm in enumerate(ORDER):
            color = COLORS[i]
            ax.text(
                -0.045,
                3 - i,
                arm,
                va="center",
                ha="right",
                color=color,
                weight="bold",
                fontsize=11.5,
                transform=ax.get_yaxis_transform(),
            )
            measures = TERMS[:2] if j == 0 else (TERMS[j + 1],)
            for z, key in enumerate(measures):
                record = rows[arm][key]
                y = 3 - i + ((0.146 if z == 0 else -0.146) if j == 0 else 0)
                lo, hi = record["ci95"]
                ax.hlines(y, lo, hi, linewidth=1.65, color=color)
                ax.vlines([lo, hi], y - 0.058, y + 0.058, color=color, linewidth=1.25)
                ax.scatter(
                    record["mean"],
                    y,
                    s=43,
                    edgecolor=color,
                    facecolor="white" if j == 0 and z == 0 else color,
                    linewidth=1.6,
                    zorder=3,
                )
        ax.set_xlabel("Nats per target", fontsize=9.2, color=light, labelpad=8)
    for x, f, label in ((0.054, "white", "4K crop"), (0.155, ink, "16K input")):
        fig.add_artist(
            Line2D(
                [x],
                [0.124],
                transform=fig.transFigure,
                marker="o",
                markersize=6,
                markerfacecolor=f,
                markeredgecolor=ink,
                markeredgewidth=1.4,
            )
        )
        caption(x + 0.012, 0.124, label, 10.2, color=light)
    caption(
        0.30,
        0.124,
        "Positive values in the final panel favor 16K. All four intervals include zero.",
        10.4,
        color=ink,
        weight="bold",
    )
    caption(
        0.048,
        0.056,
        "256 development documents   •   10,000 paired resamples within domain   •   95% intervals   •   One training seed   •   65K input quality untested here",
        9.7,
        color=light,
    )
    info = (
        {"Date": None}
        if kind == "svg"
        else {"CreationDate": None, "ModDate": None} if kind == "pdf" else {}
    )
    if kind == "svg":
        from io import BytesIO

        stream = BytesIO()
        fig.savefig(stream, format=kind, metadata=info)
        sys.stdout.buffer.write(
            b"\n".join(line.rstrip() for line in stream.getvalue().split(b"\n"))
        )
    else:
        fig.savefig(sys.stdout.buffer, format=kind, metadata=info)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--format", choices=("csv", "png", "svg", "pdf"), default="csv")
    kind = p.parse_args().format
    if kind == "csv":
        values(checked(), sys.stdout)
    else:
        figure(checked(), kind)
