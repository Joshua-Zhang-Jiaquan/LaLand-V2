"""Pure, caller-independent SVG and CSV from the same verified rows."""

import csv
import io
import math
from xml.sax.saxutils import escape

from .records import ARMS, records

INK = "#142D40"
MUTED = "#445E70"
GRID = "#D6E1E8"
# The two masked models can coincide. Leave the outer ring and the solid
# stroke of S27 visible behind the smaller marker and broken line of S28.
STYLE = {
    "S27": ("#145E9B", "Masked ×1"),
    "S28": ("#B44610", "Masked ×2"),
    "S30": ("#7946A0", "AR ×2"),
    "S37": ("#007569", "Sparse AR ×1"),
}
LEFT, RIGHT, HEIGHT = 108, 808, 236


def tabulate(doc):
    rows = list(records(doc))
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def text(x, y, value, size=19, color=INK, weight=400, anchor="start"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>')


def line(x, y, end, bottom, color=GRID, width=1):
    return (f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{end:.2f}" y2="{bottom:.2f}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def label(v, signed=False, places=5):
    if v == 0:
        return "0"
    sign = "+" if signed else ""
    if abs(v) >= 1000 or abs(v) < 10**-places:
        return f"{v:{sign}.2e}".replace("-", "−")
    return f"{v:{sign}.{places}f}".replace("-", "−")


def scale(series, gap):
    """Separate padded linear scales. Always include equality in the gap panel."""
    values = [v for ys in series.values() for v in ys]
    if gap:
        values.append(0)
    low, high = min(values), max(values)
    span = high - low
    unit = 10 ** math.floor(math.log10(span / 5))
    tick = next(m * unit for m in (1, 2, 2.5, 5, 10) if m * unit >= span / 5)
    lo, hi = low - 0.08 * span, high + 0.08 * span
    ticks = range(math.ceil(lo / tick), math.floor(hi / tick) + 1)
    return lo, hi, [i * tick for i in ticks]


def spread(ys, top):
    """Keep endpoint text in value order and at least 31 pixels apart."""
    result = {}
    y = top
    for i, key in enumerate(sorted(ys, key=ys.get)):
        limit = top + HEIGHT - (len(ys) - 1 - i) * 31
        result[key] = min(limit, max(ys[key], y))
        y = result[key] + 31
    return result


def symbol(name, x, y, title=""):
    color = STYLE[name][0]
    shapes = {
        "S27": f'<circle r="7" fill="white" stroke="{color}" stroke-width="3"/>',
        "S28": '<path d="M0 -5 L5 0 L0 5 L-5 0 Z"/>',
        "S30": '<path d="M0 -8 L7 6 L-7 6 Z"/>',
        "S37": '<rect x="-6" y="-6" width="12" height="12" rx="1"/>',
    }
    hint = f"<title>{escape(title)}</title>" if title else ""
    return (f'<g transform="translate({x:.2f} {y:.2f})" fill="{color}">'
            f'{hint}{shapes[name]}</g>')


def stroke(name, points):
    coords = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
    base = f'<polyline points="{coords}" fill="none" stroke-linejoin="round"'
    width = 4 if name == "S27" else 3
    if name == "S28":
        base += ' stroke-dasharray="10 7"'
        yield base + ' stroke="white" stroke-width="5"/>'
    yield base + f' stroke="{STYLE[name][0]}" stroke-width="{width}"/>'


def panel(rows, x, visible, key, top):
    gap = key == "gap_16k_minus_4k"
    head, note = (("16K minus 4K", "Nats per token · Negative values favor 16K")
                  if gap else ("16K loss", "Nats per token · Lower is better"))
    series = {name: [r[key] for r in rr] for name, rr in rows.items()}
    lo, hi, ticks = scale(series, gap)
    def y(v):
        return top + HEIGHT * (hi - v) / (hi - lo)

    last = rows["S27"][-1]["step"]
    yield f'<g id="{key}">'
    yield text(32, top-26, head, 25, INK, 700)
    yield text(250 if gap else 175, top-26, note, 19, MUTED)
    yield text(1046, top-26, f"At update {last:,}", 18, MUTED, 600, "end")
    for i in visible:
        yield line(x[i], top, x[i], top+HEIGHT, "#E5EBF0")
    for tick in ticks:
        zero = gap and tick == 0
        yield line(LEFT, y(tick), RIGHT, y(tick), "#667F8C" if zero else GRID, 2 if zero else 1)
        yield text(LEFT-19, y(tick)+6, label(tick, gap, 3 if gap else 2), 18,
                   INK if zero else MUTED, 700 if zero else 400, "end")
    ends = {name:y(ys[-1]) for name, ys in series.items()}
    labels = spread(ends,top)
    for name, ys in series.items():
        color = STYLE[name][0]
        yield line(RIGHT+9, ends[name], 852, labels[name], color, 1.5)
        yield text(863, labels[name]+7, name, 20, color, 700)
        yield text(1046, labels[name]+7, label(ys[-1], gap), 20, INK, 600, "end")
        yield from stroke(name, zip(x,map(y,ys),strict=True))
    for name, ys in series.items():
        for pos, val, row in zip(x,ys,rows[name],strict=True):
            title = f"{name} · {row['positions']:,} positions · {head} {label(val,gap,7)}"
            yield symbol(name,pos,y(val),title)
    yield "</g>"


def figure(doc):
    rows = {name[:3].upper(): [] for name in ARMS}
    for r in records(doc):
        rows[r["model"]].append(r)
    first = rows["S27"]
    pos = [r["positions"] for r in first]
    x = [LEFT + (v-pos[0])*(RIGHT-LEFT)/(pos[-1]-pos[0]) for v in pos]
    # Keep the last tick and thin text only. Every measured point stays on both curves.
    n = len(pos)-1
    skip = math.ceil(n / 6)
    visible = [*range(0,n-skip+1,skip),n]
    title = "Strict causal loss at matched training positions"
    desc = (f"Seed 42 development means from update 512 through {doc['last']}. "
            "Upper curves show 16K loss. The shaded row gives S28 minus S27 at labeled position counts. "
            "Lower curves show 16K minus 4K on the same suffixes. Both panels use nats per token.")
    yield ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 962" width="1080" '
           'height="962" role="img" aria-labelledby="title desc" '
           'font-family="Arial, Helvetica, sans-serif">')
    yield f'<title id="title">{title}</title>'
    yield f'<desc id="desc">{desc}</desc>'
    yield '<rect width="1080" height="962" fill="white"/>'
    yield text(32,36,"PHASE C  ·  DEVELOPMENT",18,"#145E9B",700)
    yield text(1046,36,"Seed 42  ·  256 documents  ·  256 suffix tokens each",19,MUTED,400,"end")
    yield text(32,83,title,34,INK,700)
    for start,(name,(color,description)) in zip((34,302,569,794), STYLE.items(),strict=True):
        yield from stroke(name, ((start,120),(start+45,120)))
        yield symbol(name,start+22.5,120)
        yield text(start+58,127,name,20,color,700)
        yield text(start+110,127,description,19)
    yield line(32,146,1046,146)
    yield from panel(rows,x,visible,"nll_16k",202)
    yield '<rect x="32" y="452" width="1014" height="78" rx="6" fill="#EFF4F8"/>'
    yield text(50,480,"S28 minus S27 at 16K",19,INK,700)
    yield text(1028,480,"Negative values favor S28",18,MUTED,400,"end")
    for i in visible:
        delta = rows["S28"][i]["nll_16k"] - first[i]["nll_16k"]
        yield text(x[i],515,label(delta,True),18,INK,600,"middle")
    yield from panel(rows,x,visible,"gap_16k_minus_4k",606)
    for i in visible:
        yield text(x[i],872,f"{pos[i]/1e6:,.1f}M",19,INK,600,"middle")
    for i, row in enumerate(first):
        yield text(x[i],898,row["step"],18,MUTED,400,"middle")
    yield text(1046,872,"Positions",19,INK,600,"end")
    yield text(1046,898,"Update",18,MUTED,400,"end")
    yield line(32,914,1046,914)
    yield text(32,944,"Each update covers 524,288 positions. Compute varies by model. "
               "The multiplier counts state updates.",18,MUTED)
    yield "</svg>"


def draw(doc):
    return ("\n".join(figure(doc)) + "\n").encode()
