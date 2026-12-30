"""Static SVG and full precision CSV, with a single validated source for both."""

import csv
import io
from xml.sax.saxutils import escape

from .records import STEPS, require

INK = "#162A42"
SUB = "#415972"
GRID = "#D8E1EB"
BLUE = "#005D86"
ORANGE = "#A3410A"


def tabulate(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def text(x, y, value, size=21, ink=INK, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{ink}" text-anchor="{anchor}">{escape(str(value))}</text>')


def rule(x1, x2, y):
    return f'<line x1="{x1}" x2="{x2}" y1="{y}" y2="{y}" stroke="{GRID}" stroke-width="1.5"/>'


def series(points, ar):
    color, dash = (BLUE, "") if ar else (ORANGE, ' stroke-dasharray="10 6"')
    coords = " ".join(f"{x},{y:.2f}" for x, y in points)
    yield (f'<polyline fill="none" stroke="{color}" stroke-width="3.5" '
           f'stroke-linejoin="round"{dash} points="{coords}"/>')
    for x, y in points:
        if ar:
            yield f'<circle cx="{x}" cy="{y:.2f}" r="3.5" fill="{color}"/>'
        else:
            yield (f'<rect x="{x-3}" y="{y-3:.2f}" width="6" height="6" '
                   f'fill="white" stroke="{color}" stroke-width="2"/>')


def ordinate(nll):
    require(5.94 < nll < 7.42, "NLL outside plot")
    return 572 - (nll - 6) * 230


def facet(left, label, rows):
    yield text(left, 233, label, 24, INK, 700)
    for nll in (6, 6.25, 6.5, 6.75, 7, 7.25):
        y = ordinate(nll)
        yield text(left - 19, y+7, f"{nll:.2f}", 19, SUB, 400, "end")
        yield rule(left, left+456, y)
    for i, step in enumerate(STEPS):
        x = left + 152*i
        yield text(x, 607, step, 19, SUB, 400, "middle")
    yield text(left+228, 640, "Training update", 20, SUB, 400, "middle")
    for row in rows:
        ar = row["decoder"] == "ar"
        code = row["screen"]
        points = [(left + 152*i, ordinate(row[f"causal_nll_{s}"])) for i,s in enumerate(STEPS)]
        yield f'<g id="curve-{code}">'
        yield from series(points, ar)
        label = f'{code}   {row["causal_nll_512"]:.4f}'
        yield text(left+475, points[-1][1]+7, label, 22, BLUE if ar else ORANGE, 700)
        yield "</g>"


def bar(x, y, width, value, maximum, color, end):
    require(0 <= value <= maximum, "value outside bar scale")
    yield f'<rect x="{x}" y="{y-6}" width="{width}" height="12" fill="#E3EAF0"/>'
    if value:
        size = width * value / maximum
        yield f'<rect x="{x}" y="{y-6}" width="{size:.2f}" height="12" fill="{color}"/>'
    yield text(end, y+7, f"{value:,.0f}", 22, INK, 700, "end")


def comparison(rows):
    yield rule(50, 1470, 662)
    for x, heading, sub in (
        (50, "Model", "Reader and decoder"),
        (421, "Linked exact", "512 queries at update 512"),
        (779, "Net recovery", "40 single keys at update 512"),
        (1136, "Training rate", "0–500k positions per second"),
    ):
        yield text(x, 704, heading, 25, INK, 700)
        yield text(x, 734, sub, 19, SUB)
    yield rule(50, 1470, 753)
    for i, row in enumerate(rows):
        y = 785 + i*53
        ar = row["decoder"] == "ar"
        color = BLUE if ar else ORANGE
        code = row["screen"]
        decoder = "AR" if ar else "masked"
        yield f'<g id="metrics-{code}">'
        yield text(50, y+7, code, 22, color, 700)
        yield text(120, y+7, f'{row["reader"].title()} · {decoder}', 21)
        yield from bar(421,y,229,row["linked_exact_512"],512,color,718)
        yield from bar(779,y,229,row["net_total_512"],40,color,1065)
        yield from bar(1136,y,211,row["positions_per_second"],500000,color,1470)
        yield "</g>"
        if i == 1:
            yield rule(50, 1470, y+26)
    yield rule(50, 1470, 974)


def graphic(rows):
    title = "16K text prediction and answer recovery"
    sparse, *lexical = rows
    linked = [r["linked_exact_512"] for r in lexical]
    require(sparse["linked_exact_512"] == 0
            and all(r["causal_nll_512"] > sparse["causal_nll_512"] for r in lexical),
            "headline inconsistent with endpoints")
    require(all(r["short_nll_512"] < r["causal_nll_512"] for r in rows), "prefix comparison")
    finding = (f'S37 had the lowest text loss and recovered no linked answers. '
               f'The lexical readers recovered {min(linked)}–{max(linked)} of 512.')
    yield ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1520 1110" '
           'width="1520" height="1110" role="img" aria-labelledby="title desc" '
           'font-family="Arial, Helvetica, sans-serif">')
    yield f'<title id="title">{title}</title>'
    yield (f'<desc id="desc">{finding} The shared axes show causal language loss over four '
           'updates. The lower panel gives answer counts and eight-GPU training rates.</desc>')
    yield '<rect width="1520" height="1110" fill="white"/>'
    yield text(50, 43, "DEVELOPMENT   /   FOUR NOMINEES FROM 38 SCREENS", 18, BLUE, 700)
    yield text(1470,43,"Seed 42    ·    268,435,456 positions per model    ·    8 H100s",
               19,SUB,400,"end")
    yield text(50, 96, title, 43, INK, 700)
    yield text(50, 136, finding, 24)
    yield rule(50,1470,157)
    yield text(50, 191, "Causal NLL   ·   nats per token   ·   lower is better", 21, SUB)
    yield from series([(918,184),(968,184)], True)
    yield text(984,191,"Autoregressive (AR)",20)
    yield from series([(1214,184),(1264,184)], False)
    yield text(1280,191,"Masked diffusion",20)
    yield from facet(115, "Single pass", rows[:2])
    yield from facet(852, "Two state updates", rows[2:])
    yield from comparison(rows)
    yield text(50, 1009, "Net recovery counts exact answers with evidence minus exact answers "
               "after removal, across 20 English and 20 Chinese probes.", 20, SUB)
    yield text(50, 1044, "Rates cover training updates 21–120 across all eight GPUs. "
               "Equal training positions can require different amounts of compute.",20,SUB)
    yield text(50, 1079, "All four models had slightly lower loss with a 4K prefix on the same "
               "target text at update 512.", 20, INK, 700)
    yield "</svg>"


def draw(rows):
    return ("\n".join(graphic(rows)) + "\n").encode()
