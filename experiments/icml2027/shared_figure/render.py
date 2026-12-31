"""Portable SVG and full-precision CSV from the same paired development reports."""

import csv
import io
from xml.sax.saxutils import escape

from .records import check, REF

INK = "#172D40"
SUB = "#435A6B"
RULE = "#D2DFE7"
AMBER = "#A94513"
BLUE = "#005F88"


def tabulate(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[1]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def text(x, y, s, size=20, color=INK, weight=400, anchor="start"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')


def line(x, y, end, bottom, color=RULE, width=1):
    return (f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{end:.2f}" y2="{bottom:.2f}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def header(reference):
    check(reference["model"] == REF, "Expected a fixed reference")
    yield text(32, 36, "LANGUAGE MODELING  ·  DEVELOPMENT", 18, BLUE, 700)
    yield text(1208, 36, "16 paired texts  ·  15,312 target bytes  ·  4 domains",
               19, SUB, 400, "end")
    yield text(32, 85, "4K loss against Qwen3.5-4B", 36, INK, 700)
    yield text(32, 120, "Bits per byte  ·  Lower is better  ·  Equal domain weights", 20, SUB)
    value = f'Fixed Qwen reference    {reference["bpb_9728"]:.4f}'
    limits = f'95% interval   [{reference["bpb_9728_ci95_low"]:.4f}, {reference["bpb_9728_ci95_high"]:.4f}]'
    yield text(1208, 84, value, 23, INK, 700, "end")
    yield text(1208, 120, limits, 20, SUB, 400, "end")
    yield line(32, 142, 1208, 142, SUB, 1.5)


def axes():
    for start, tag, title, note in (
        (32, "A", "Reader loss", "At each checkpoint"),
        (376, "B", "Remaining gap", "Reader − Qwen at step 9,728"),
        (824, "C", "Change in gap", "Step 9,728 − step 8,834"),
    ):
        yield text(start, 181, tag, 25, SUB, 700)
        yield text(start+35, 181, title, 25, INK, 700)
        yield text(start, 214, note, 20, SUB)
    for x in (348, 795):
        yield line(x, 161, x, 514)
    for y in (326, 389, 452):
        yield line(32, y, 1208, y, "#E7EDF0")
    yield text(32, 251, "Reader", 18, SUB, 700)
    for x, label in ((211, "8,834"), (318, "9,728"), (764, "Gap"), (1208, "Change")):
        yield text(x, 251, label, 18, SUB, 700, "end")
    yield line(32, 264, 1208, 264)
    for x, label in ((392, "0"), (512, "0.5"), (632, "1.0"),
                     (874, "−0.08"), (978, "−0.04"), (1082, "0")):
        yield text(x, 251, label, 18, SUB, 400, "middle")
        yield line(x, 264, x, 514, SUB if label=="0" else RULE, 2 if label=="0" else 1)


def interval(row, key, y):
    gap = key == "gap_9728"
    zero, span, end, ink = (392, 240, 764, AMBER) if gap else (1082, 2600, 1208, BLUE)
    low, mu, high = row[key+"_ci95_low"], row[key], row[key+"_ci95_high"]
    lo, x, hi = (zero + span*n for n in (low, mu, high))
    check((392 < lo < x < hi < 651) if gap else (834 < lo < x < hi < 1082),
          "Interval outside registered layout")
    yield f'<g id="{row["model"]}-{key}">'
    yield f'<title>{mu:+.6f} [{low:+.6f}, {high:+.6f}]</title>'
    yield line(lo, y, hi, y, ink, 3)
    for cap in (lo, hi):
        yield line(cap, y-7, cap, y+7, ink, 2)
    if gap:
        yield f'<circle cx="{x:.2f}" cy="{y}" r="7" fill="{ink}"/>'
    else:
        yield f'<rect x="{x-6:.2f}" y="{y-6}" width="12" height="12" fill="{ink}"/>'
    signed = f"{mu:+.4f}".replace("-", "−")
    yield text(end, y+7, signed, 20, ink, 700, "end")
    yield "</g>"


def figure(rows):
    reference, *readers = rows
    check(len(readers)==4 and all(
        r["gap_change_ci95_high"] < 0 < r["gap_9728_ci95_low"]
        and r["above_reference_8834"] == r["above_reference_9728"] == 16
        for r in readers), "Caption disagrees with evidence")
    finding = "All four readers improved on average. Qwen had lower loss on each of the 16 texts at both steps."
    scope = "This comparison covers 4K texts only. Training budgets are uncontrolled."
    yield ('<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="642" '
           'viewBox="0 0 1240 642" role="img" aria-labelledby="title desc" '
           'font-family="Arial, Helvetica, sans-serif">')
    yield '<title id="title">Reader loss on 16 shared 4K texts against Qwen3.5-4B</title>'
    yield (f'<desc id="desc">{finding} Circles show reader loss minus Qwen at step 9,728. '
           'Squares show change in the gap since step 8,834. Whiskers give paired 95% '
           f'intervals in bits per byte. {scope}</desc>')
    yield '<rect width="1240" height="642" fill="white"/>'
    yield from header(reference)
    yield from axes()
    for i, r in enumerate(readers):
        y = 294 + i*63
        yield text(32, y+8, r["model"], 22, INK, 700)
        yield text(211, y+8, f'{r["bpb_8834"]:.4f}', 21, INK, 400, "end")
        yield text(318, y+8, f'{r["bpb_9728"]:.4f}', 21, INK, 400, "end")
        yield from interval(r, "gap_9728", y)
        yield from interval(r, "gap_change", y)
    yield line(32, 514, 1208, 514, SUB, 1.5)
    yield text(32, 548, "Whiskers show paired 95% intervals from 10,000 draws. "
               "The two plots use different scales.", 20, SUB)
    yield text(32, 585, finding, 20, INK, 700)
    yield text(32, 617, scope, 20, SUB)
    yield "</svg>"


def draw(rows):
    return ("\n".join(figure(rows)) + "\n").encode()
