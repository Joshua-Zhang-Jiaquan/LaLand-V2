"""Plot only directly measured, paired differences with their own uncertainty."""

import csv
import io
from xml.sax.saxutils import escape

from .records import check

INK = "#142E42"
MUTED = "#435C6D"
RULE = "#D5E0E6"
BLUE = "#125F89"
BROWN = "#A34818"


def csv_bytes(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def text(x, y, label, size=20, ink=INK, weight=400, anchor="start"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{ink}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')


def line(x, y, end, bottom, ink=RULE, width=1):
    return (f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{end:.2f}" y2="{bottom:.2f}" '
            f'stroke="{ink}" stroke-width="{width}"/>')


def signed(value, digits=4):
    if value == 0:
        return "0"
    if abs(value) < 0.00005:
        digits = 6
    return f"{value:+.{digits}f}".replace("-", "−")


def whisker(r, center, scale, y, accent=False):
    mean, low, high = (r[f] for f in ("paired_difference", "ci95_low", "ci95_high"))
    color = BROWN if accent else BLUE
    l, x, h = (center + scale * value for value in (low, mean, high))
    name = f"{r['panel']}-{r['contrast_key']}-{r['slot']}"
    yield f'<g id="{name}">'
    yield f'<title>{signed(mean,6)} [{signed(low,6)}, {signed(high,6)}]</title>'
    yield line(l, y, h, y, color, 3)
    for end in (l, h):
        yield line(end, y-6, end, y+6, color, 2)
    if accent:
        yield (f'<rect x="{x-5.5:.2f}" y="{y-5.5}" width="11" height="11" '
               f'fill="white" stroke="{color}" stroke-width="3"/>')
    else:
        yield f'<circle cx="{x:.2f}" cy="{y}" r="6.5" fill="{color}"/>'
    yield "</g>"


def main_panel(rows):
    yield text(30, 165, "A", 25, BLUE, 700)
    yield text(66, 165, "Original prefix", 25, INK, 700)
    yield text(1168, 165, "Gain = 4K loss − condition loss", 20, MUTED, 400, "end")
    yield text(30, 201, "Condition", 18, MUTED, 700)
    for x, label in ((444, "Mean loss"), (560, "Gain"), (1168, "Paired 95% interval")):
        yield text(x, 201, label, 18, MUTED, 700, "end")
    yield line(30, 212, 1168, 212)
    for tick in (-.04, -.02, 0):
        x = 845 + 4700 * tick
        yield text(x, 201, signed(tick, 2), 17, MUTED, 400, "middle")
        yield line(x, 212, x, 362, RULE if tick else MUTED, 1 if tick else 2)
    for i, r in enumerate(rows):
        y = 232 + 37*i
        yield text(30, y+7, r["condition"])
        yield text(444, y+7, f"{r['mean_nll']:.5f}", 20, INK, 400, "end")
        if r["contrast_key"] is None:
            yield text(560, y+7, "—", 20, MUTED, 400, "end")
            yield text(1168, y+7, "Reference", 19, MUTED, 400, "end")
            continue
        low, high = r["ci95_low"], r["ci95_high"]
        check(-.05 <= low <= high <= .01, "Gain outside axis")
        yield from whisker(r, 845, 4700, y)
        yield text(560, y+7, signed(r["paired_difference"]), 20, BLUE, 700, "end")
        ci = f"[{signed(low,5)}, {signed(high,5)}]"
        yield text(1168, y+7, ci, 20, INK, 400, "end")


def slots(rows, left):
    tag, start, center, labels, end = ("B", 30, 377, 138, 608) if left else ("C", 659, 910, 661, 1168)
    title = "Recovery from cueing" if left else "Sensitivity to prefix identity"
    contrast = "Native loss − cued loss" if left else "Swapped prefix loss − original prefix loss"
    yield text(start, 414, tag, 25, BLUE, 700)
    yield text(start+36, 414, title, 25, INK, 700)
    yield text(start, 446, contrast, 20, MUTED)
    for tick in (-.08, -.04, 0, .04, .08):
        x = center + tick * 1500
        yield line(x, 466, x, 711, RULE if tick else MUTED, 1 if tick else 2)
        yield text(x, 736, signed(tick, 2), 17, MUTED, 400, "middle")
    for i, r in enumerate(rows):
        second = i % 2
        y = 486 + 84*(i//2) + 32*second
        if left and not second:
            yield text(30, y+9, r["slot"].title(), 20, INK, 700)
            yield text(30, y+34, f"{r['targets']:,}", 18, MUTED)
        ink = BROWN if second else BLUE
        yield text(labels, y+7, r["condition"], 19, ink, 600)
        check(-.08 <= r["ci95_low"] <= r["ci95_high"] <= .08, "Slot interval outside axis")
        yield from whisker(r, center, 1500, y, second)
        yield text(end, y+7, signed(r["paired_difference"]), 19, ink, 600, "end")


def figure(rows):
    by = {p: [r for r in rows if r["panel"] == p] for p in "ABC"}
    a, b, c = by.values()
    check(len(a) == 4 and len(b) == len(c) == 6, "Unexpected panel size")
    check(a[2]["ci95_low"] < 0 < a[2]["ci95_high"] and a[1]["ci95_high"] < 0
          and all(r["slot"] == "all" and r["ci95_low"] > 0 for r in b[:2]),
          "Caption disagrees with measured differences")
    title = "Cueing and prefix swaps on packed 65K rows"
    finding = "Cueing reduced native loss on both prefixes overall. The cued comparison with 4K includes zero."
    caveat = "Only 2 of 40 ending source members extend past 4K. Each 32-slot block contributes one first slot."
    desc = ("F2 on 40 development rows and 20 reciprocal pairs. First and later counts are scored "
            f"targets. Intervals are paired within each contrast. {finding} {caveat}")
    yield ('<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="852" '
           'viewBox="0 0 1200 852" role="img" aria-labelledby="title desc" '
           'font-family="Arial, Helvetica, sans-serif">')
    yield f'<title id="title">{title}</title>'
    yield f'<desc id="desc">{desc}</desc>'
    yield '<rect width="1200" height="852" fill="white"/>'
    yield text(30, 35, "F2 DEVELOPMENT  ·  EXPLORATORY", 18, BLUE, 700)
    yield text(1168, 35, "Step 8,954  ·  One training seed (42)  ·  CPU BF16", 19, MUTED, 400, "end")
    yield text(30, 80, title, 34, INK, 700)
    yield text(30, 113, "40 rows  ·  20 reciprocal pairs  ·  Nats per target  ·  Bars show paired 95% intervals",
               20, MUTED)
    yield line(30, 129, 1168, 129, MUTED, 1.5)
    yield from main_panel(a)
    yield line(30, 375, 1168, 375, MUTED, 1.5)
    yield line(632, 393, 632, 739)
    for y in (544, 628):
        yield line(30, y, 1168, y)
    yield from slots(b, True)
    yield from slots(c, False)
    yield line(30, 757, 1168, 757, MUTED, 1.5)
    yield text(30, 794, finding, 20, INK, 600)
    yield text(30, 828, caveat, 20, MUTED)
    yield "</svg>"


def svg_bytes(rows):
    return ("\n".join(figure(rows)) + "\n").encode()
