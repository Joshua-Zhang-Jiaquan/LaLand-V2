"""Four matched comparisons at verified stage endpoints. No plotting dependency."""

from html import escape
from math import ceil, floor
from .render import READERS, endpoints, readout

INK = "#143244"
GRAY = "#486171"
GRID = "#dee7ea"
COLORS = {"F1": "#3777af", "F2": "#006357", "H1": "#aa5c12", "H2": "#7e468a"}
LABELS = ("65K", "131K", "262K", "524K")


def svg(items):
    readout(items)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="922" viewBox="0 0 1220 922" role="img" aria-labelledby="name desc">',
        '<title id="name">LaLand-V2 development results at matched training checkpoints</title>',
        '<desc id="desc">Lower ordinary loss is better. More latest answers is better. Positive full minus local loss means the full window is worse. Positive cost-adjusted gain favors the second query. Lines connect training stages with different exposure.</desc>',
        '<rect width="1220" height="922" fill="#f4f7f8"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    write = parts.append

    def label(x, y, value, size=15, c=GRAY, weight=400, anchor="start"):
        write(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{c}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def line(x, y, u, v, c=GRID, w=1, dash=""):
        attr = f' stroke-dasharray="{dash}"' if dash else ""
        write(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" stroke="{c}" stroke-width="{w}"{attr}/>'
        )

    def point(x, y, a):
        c = COLORS[a]
        fill = "#ffffff" if a.endswith("1") else c
        style = f'fill="{fill}" stroke="{c}" stroke-width="2.5"'
        if a.startswith("F"):
            write(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" {style}/>')
        else:
            write(f'<path d="M{x:.2f},{y-6:.2f} l6,6 -6,6 -6,-6 z" {style}/>')

    label(33, 35, "LALAND-V2     /     CYCLE 4     /     SEED 42", 15, "#006357", 700)
    label(33, 76, "Two reads of the same memory", 33, INK, 700)
    label(
        33,
        105,
        "F is flat. H uses high and low modules. Each point is a training stage.",
        17,
    )
    for a, x, y in zip(READERS, (803, 1000, 803, 1000), (42, 42, 85, 85)):
        line(x - 18, y, x + 18, y, COLORS[a], 2)
        point(x, y, a)
        label(
            x + 28,
            y + 5,
            a + "   " + ("one read" if a[1] == "1" else "two reads"),
            16,
            INK,
            600,
        )

    def series(d, arm, kind):
        if kind == "cost":
            return (d["cost"] or {}).get(arm[0])
        record = d["readers"][arm]
        v = record[kind]
        return v if kind == "penalty" else (v, v, v)

    for j, (kind, name, unit) in enumerate(
        (
            (
                "nll16",
                "Ordinary text",
                "16K loss in nats per target  /  Lower is better",
            ),
            (
                "revised",
                "Replacing a changed fact",
                "Latest answer correct out of 40  /  Higher is better",
            ),
            (
                "penalty",
                "Full history versus the last 4K",
                "Loss difference on packed text  /  Below zero favors full",
            ),
            (
                "cost",
                "Two reads at equal optimizer cost",
                "Relative loss reduction  /  Above zero favors two reads",
            ),
        )
    ):
        x0 = 31 + 590 * (j % 2)
        y0 = 130 + 350 * (j // 2)
        write(
            f'<rect x="{x0}" y="{y0}" width="568" height="332" rx="13" fill="#ffffff" stroke="{GRID}"/>'
        )
        label(x0 + 22, y0 + 35, name, 22, INK, 700)
        label(x0 + 22, y0 + 60, unit, 15)
        arms = ("F2", "H2") if kind == "cost" else READERS
        vals = [s for a in arms for d in items if (s := series(d, a, kind)) is not None]
        lo, hi = (min(r[1] for r in vals), max(r[2] for r in vals)) if vals else (0, 0)
        if kind == "nll16":
            ticks = [
                i / 10 for i in range(floor(10 * lo - 0.08), ceil(10 * hi + 0.08) + 1)
            ]
            fmt = "{:.1f}"
        elif kind == "revised":
            ticks = list(range(max(0, 5 * floor((lo - 1) / 5)), 41, 5))
            fmt = "{}"
        elif kind == "penalty":
            ticks = [
                i / 50 for i in range(min(0, floor(50 * lo)), max(1, ceil(50 * hi)) + 1)
            ]
            fmt = "{:.2f}"
        else:
            ticks = list(range(min(-1, floor(lo)), max(1, ceil(hi)) + 1))
            fmt = "{}%"
        left, right = x0 + 76, x0 + 537
        top, bottom = y0 + 85, y0 + 280
        span = (right - left) / len(items)

        def x(i):
            return left + span * (i + 0.5)

        def y(v):
            return bottom - (bottom - top) * (v - ticks[0]) / (ticks[-1] - ticks[0])

        for k in ticks:
            line(left, y(k), right, y(k), GRAY if k == 0 else GRID)
            label(left - 12, y(k) + 5, fmt.format(k), 14, anchor="end")
        if kind == "cost":
            line(left, y(0.5), right, y(0.5), "#516a7a", 1.4, "6 4")
            label(left + 6, y(0.5) - 5, "F2 target +0.5%", 13)
        for i, d in enumerate(items):
            label(x(i), bottom + 30, LABELS[i], 15, INK, 600, "middle")
            if kind == "cost" and all(series(d, a, kind) is None for a in arms):
                label(x(i), y(-1), "No match", 13, GRAY, 400, "middle")
        for m, a in enumerate(arms):
            prev = None
            for i, d in enumerate(items):
                score = series(d, a, kind)
                if score is None:
                    prev = None
                    continue
                v, l, h = score
                X = x(i) + ((m - 1.5) * 19 if kind == "penalty" else 0)
                Y = y(v)
                if kind == "penalty" or kind == "cost":
                    line(X, y(l), X, y(h), COLORS[a], 2)
                    for bound in (l, h):
                        line(X - 5, y(bound), X + 5, y(bound), COLORS[a], 1.8)
                if prev and kind != "penalty":
                    line(*prev, X, Y, COLORS[a], 2)
                prev = X, Y
            for i, d in enumerate(items):
                score = series(d, a, kind)
                if score is not None:
                    point(
                        x(i) + ((m - 1.5) * 19 if kind == "penalty" else 0),
                        y(score[0]),
                        a,
                    )
    stages = "   /   ".join(
        f'{LABELS[i]} at {d["positions"]/1e9:.2f}B' for i, d in enumerate(items)
    )
    label(33, 855, "Context and cumulative positions     " + stages, 17, INK, 600)
    label(
        33,
        884,
        "Whiskers show paired 95% intervals. Comparisons reuse development examples. Width and exposure change together.",
        16,
    )
    write("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    print(svg(endpoints()), end="")
