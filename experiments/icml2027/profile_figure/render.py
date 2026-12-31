"""A static paired loss forest and matched activity plot with the same four rows."""

import csv
import io
from xml.sax.saxutils import escape

from .records import check

INK = "#172B3D"
MUTED = "#40586A"
RULE = "#CEDAE1"
BLUE = "#125F89"
RUST = "#A14A15"


def tabulate(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def text(x, y, value, size=20, color=INK, weight=400, anchor="start"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')


def line(x, y, end, bottom, color=RULE, width=1):
    return (f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{end:.2f}" y2="{bottom:.2f}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def loss_x(gain):
    return 604 + 3400 * gain


def busy_x(percent):
    return 769 + 2.8 * percent


def periodic(x, y):
    return (f'<rect x="{x-6:.2f}" y="{y-6}" width="12" height="12" '
            f'stroke="{RUST}" stroke-width="3" fill="white"/>')


def dot(x, y):
    return f'<circle cx="{x:.2f}" cy="{y}" r="7" fill="{BLUE}"/>'


def axes():
    yield text(30, 136, "A", 25, BLUE, 700)
    yield text(66, 136, "Paired loss in nats per target", 25, INK, 700)
    yield text(30, 168, "Gain is 4K loss minus 65K loss. Positive values favor 65K.", 20, MUTED)
    yield text(760, 136, "B", 25, BLUE, 700)
    yield text(796, 136, "GPU activity", 25, INK, 700)
    yield text(760, 168, "99 matched updates per reader", 20, MUTED)
    yield text(30, 209, "Reader", 18, MUTED, 700)
    for x, title in ((183, "4K NLL"), (287, "65K NLL"), (705, "Gain")):
        yield text(x, 209, title, 18, MUTED, 700, "end")
    yield text(468, 209, "Paired 95% CI", 18, MUTED, 700, "middle")
    yield periodic(771, 202)
    yield text(789, 209, "Periodic", 18, MUTED, 700)
    yield dot(939, 202)
    yield text(957, 209, "Update end", 18, MUTED, 700)
    yield line(30, 222, 1122, 222)
    yield line(732, 114, 732, 454)
    for y in (275.5, 324.5, 373.5):
        yield line(30, y, 1122, y, "#E6EDF1")
    yield line(332, 425, 604, 425)
    yield line(769, 425, 1049, 425)
    for i in range(-4, 1):
        x = loss_x(i / 50)
        yield line(x, 222, x, 425, RULE if i else MUTED, 1 if i else 2)
        tick = f"−{abs(i)/50:.2f}" if i else "0"
        yield text(x, 449, tick, 18, MUTED, 400, "middle")
    for value in range(0, 101, 25):
        x = busy_x(value)
        yield line(x, 418, x, 425, MUTED)
        yield text(x, 449, f"{value}%", 18, MUTED, 400, "middle")


def marks(row, y):
    reader = row["reader"]
    yield f'<g id="reader-{reader}">'
    yield text(30, y+7, reader, 21, INK, 700)
    for x, key in ((183, "nll_4k"), (287, "nll_65k")):
        yield text(x, y+7, f"{row[key]:.4f}", 20, INK, 400, "end")
    l, h = loss_x(row["gain_ci95_low"]), loss_x(row["gain_ci95_high"])
    yield line(l, y, h, y, BLUE, 3)
    for end in (l, h):
        yield line(end, y-7, end, y+7, BLUE, 2)
    yield dot(loss_x(row["gain_4k_minus_65k"]), y)
    gain = f"{row['gain_4k_minus_65k']:.4f}".replace("-", "−")
    yield text(705, y+7, gain, 20, BLUE, 700, "end")
    left, right = row["periodic_pct"], row["update_end_pct"]
    p, q = busy_x(left), busy_x(right)
    yield line(p, y, q, y, "#8BA1AF", 3)
    yield periodic(p, y)
    yield dot(q, y)
    yield text(p-14, y+7, f"{left:.1f}%", 20, RUST, 600, "end")
    yield text(q+14, y+7, f"{right:.1f}%", 20, BLUE, 600)
    yield "</g>"


def figure(rows):
    best = min(rows, key=lambda r: r["nll_65k"])
    check(best["reader"] == "F2" and all(r["gain_ci95_high"] < 0 for r in rows),
          "Caption disagrees with measurements")
    title = "Loss and GPU activity in the early 65K profile"
    finding = "F2 had the lowest 65K loss. All four intervals favor 4K on the constructed development rows."
    scope = "Only 2 of 40 ending source members extend past the 4K cutoff. Each suffix has 256 scored tokens."
    desc = (f"{finding} {scope} Squares show periodic activity and circles show activity at the "
            "end of the same 99 updates per reader. Exploratory cycle four, step 8,954, seed 42.")
    yield ('<svg xmlns="http://www.w3.org/2000/svg" width="1152" height="554" '
           'viewBox="0 0 1152 554" role="img" aria-labelledby="title desc" '
           'font-family="Arial, Helvetica, sans-serif">')
    yield f'<title id="title">{title}</title>'
    yield f'<desc id="desc">{desc}</desc>'
    yield '<rect width="1152" height="554" fill="white"/>'
    yield text(30, 36, "CYCLE FOUR  ·  EXPLORATORY", 19, BLUE, 700)
    yield text(1122, 36, "Profile step 8,954  ·  One training seed (42)", 19, MUTED, 400, "end")
    yield text(30, 81, title, 33, INK, 700)
    yield line(30, 98, 1122, 98, MUTED, 1.5)
    yield from axes()
    for i, row in enumerate(rows):
        yield from marks(row, 251 + 49 * i)
    yield line(30, 470, 1122, 470, MUTED, 1.5)
    yield text(30, 503, finding, 20, INK, 600)
    yield text(30, 535, scope, 20, MUTED)
    yield "</svg>"


def draw(rows):
    return ("\n".join(figure(rows)) + "\n").encode()
