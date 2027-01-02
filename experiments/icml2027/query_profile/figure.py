"""One checkpoint intervention and one equal-query comparison on aligned development data."""

from html import escape
from math import ceil, floor, log10
from sys import argv

from . import LABELS, READERS
from .audit import entries, reconcile

INK, SOFT, GRID = "#142f41", "#475f71", "#dae3e9"
GREEN, AMBER, BLUE = "#007260", "#a34713", "#355db1"
WIDTH, HEIGHT = 1120, 806
PANEL = ("contextual", "calibrated", "native", "context_alternative")


def num(v, places=6):
    return f"{v:+.{places}f}".replace("-", "−")


def scale(values):
    """Round up to a common symmetric half-width for both views of one family."""
    lim = max((abs(b) for row in values for b in row["simultaneous"]), default=0.)
    if not lim:
        return .001
    step = 10**(floor(log10(lim))-1)
    return ceil((lim/step+1)/5)*5*step


def get():
    a, b = entries()
    levels, detail = reconcile(a, b)
    orig = a["intervention"]["effects"]
    d = {(r["width"], r["contrast"]): r for r in orig if r["contrast"] in READERS}
    e = {(r["width"], r["reader"]): r for r in b["comparison"]["effects"][:8]}
    return levels, detail, d, e


def page(levels, detail, d, e, width=16, focus="contextual"):
    assert width in (16, 4) and focus in PANEL
    uid = str(width)+focus
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
           f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="DejaVu Sans,sans-serif" '
           f'role="img" aria-labelledby="t{uid} d{uid}">',
           f'<title id="t{uid}">Neural query count at {width}K</title>',
           f'<desc id="d{uid}">Upper panel compares one versus two queries within F2. '
           'Lower panel compares two checkpoints at one query. Positive changes favor the '
           'second option in each comparison. The horizontal scales differ.</desc>',
           '<rect width="100%" height="100%" fill="#ffffff"/>']

    def label(x, y, s, size=15, color=INK, weight=400, at="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{at}">{escape(s)}</text>')

    def line(a, y, b, z, color=GRID, thick=1):
        out.append(f'<path d="M{a} {y} L{b} {z}" fill="none" stroke="{color}" '
                   f'stroke-width="{thick}"/>')

    label(33, 34, f"LALAND-V2     /     {width}K INPUT     /     64 DEVELOPMENT TEXTS     /     16,384 PREDICTIONS",
          13, SOFT, 700)
    label(32, 78, "What does F2 gain from its second neural query?", 30, weight=700)
    label(33, 111, "Positive values mean lower loss after each change. Each panel has its own scale and 95% interval family.",
          16, SOFT)
    labels = ("1   Turn on the second query in F2", "2   Switch from F1 to F2 while keeping one query")
    for j, series in enumerate((d, e)):
        lim = scale(series.values())
        def x(v):
            return round(482 + 223*v/lim, 2)
        top = 133+242*j
        line(33, top, 1087, top)
        label(33, top+33, labels[j], 19, INK, 700)
        label(1087, top+33, "Registered" if not j else "Exploratory", 15, SOFT, 700, "end")
        label(33, top+67, "Reader", 14, SOFT, 700)
        label(844, top+67, "Mean", 14, SOFT, 700, "end")
        label(1087, top+67, "Joint 95% interval", 14, SOFT, 700, "end")
        for i, reader in enumerate(PANEL):
            y = top+96+36*i
            if reader == focus:
                out.append(f'<rect x="26" y="{y-16}" width="1068" height="32" rx="4" fill="#eef3fb"/>')
        places = max(2, 1-floor(log10(lim)))
        for tick in (-lim, 0, lim):
            label(x(tick), top+67, num(tick, places) if tick else "0 nats", 13, SOFT, at="middle")
            line(x(tick), top+79, x(tick), top+221, GRID if tick else "#8295a2", 1.4 if not tick else 1)
        for i, reader in enumerate(PANEL):
            y = top+96+36*i
            r = series[width, reader]
            a, b = r["simultaneous"]
            val = r["mean"]
            color = GREEN if a > 0 else AMBER if b < 0 else BLUE
            label(33, y+5, LABELS[reader], 15, weight=700 if reader == focus else 400)
            line(x(a), y, x(b), y, color, 2.5)
            for v in a, b:
                line(x(v), y-6, x(v), y+6, color, 2)
            out.append(f'<circle cx="{x(val)}" cy="{y}" r="5.7" stroke="white" stroke-width="1.2" fill="{color}"/>')
            label(844, y+5, num(val), 15, color, 700, "end")
            label(1087, y+5, f"[{num(a)}, {num(b)}]", 15, INK, at="end")
    line(33, 617, 1087, 617)
    label(33, 650, f"{LABELS[focus]} at {width}K", 19, INK, 700)
    label(33, 674, "Loss in nats per token", 14, SOFT)
    for j, (key, title) in enumerate([("F1", "F1, one query"), ("single", "F2, one query"), ("intact", "F2, two queries")]):
        x0 = 490 + j*194
        label(x0, 649, title, 14, SOFT, 700, "middle")
        label(x0, 679, f'{levels[key, width, focus]["mean"]:.6f}', 22, INK, 700, "middle")
    r = detail[width, focus]["query"]
    label(33, 717, f'The second query corrected {r["fixed"]:,} greedy predictions and lost {r["broken"]:,}. '
          f'It lowered loss on {r["wins"]} of 64 texts.', 16, INK)
    line(33, 738, 1087, 738)
    label(33, 763, "One seed, 10B positions per checkpoint. Each interval family covers 12 contrasts using 20,000 paired document resamples.",
          14, SOFT)
    label(33, 786, "Identical accepted suffixes. The two checkpoints trained separately. The intervention changes F2 during inference only.",
          14, SOFT)
    return "\n".join(out+["</svg>"])+"\n"


def svg():
    return page(*get())


def html():
    data = get()
    tabs = [(w, r) for w in (16, 4) for r in PANEL]
    css = """*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;background:#f1f5f7;
color:#142f41;margin:0;padding:1.4rem}main{max-width:1120px;margin:auto}h1{font-size:1.4rem;margin:0}
p{margin:.45rem 0 1rem}input{position:absolute;opacity:0}label{display:inline-block;background:white;
padding:.52rem .75rem;margin:0 3px 6px 0;border:1px solid #b9c9d4;border-radius:5px;cursor:pointer}
input:focus-visible+label{outline:3px solid #376ad1}input:checked+label{color:white;background:#065b53}
output{display:none;overflow-x:auto;border:1px solid #dbe3e9;border-radius:7px;background:white;margin-top:.8rem}
svg{display:block;min-width:900px;width:100%;height:auto}small{display:block;margin-top:1rem;color:#475f71}
@media print{h1,p,label,small{display:none}body{padding:0}svg{min-width:0}}"""
    controls, panels = [], []
    for i, (m, panel) in enumerate(tabs):
        key = f"choice{i}"
        css += f"#{key}:checked~#data{i}"+"{display:block}"
        on = " checked" if not i else ""
        controls.append(f'<input id="{key}" type="radio" name="reader"{on} aria-controls="data{i}">'
                        f'<label for="{key}">{m}K · {LABELS[panel]}</label>')
        if i == 3:
            controls.append("<br>")
        panels.append(f'<output id="data{i}" for="{key}">{page(*data,m,panel)}</output>')
    return ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>LaLand-V2 · Neural query count</title><style>'+css+'</style>'
            '<main><h1>Compare F2 with and without the second neural query</h1>'
            '<p>Select an input length and reader for the loss and greedy counts. F1 and F2 trained '
            'separately with one and two neural queries. Both trained for 10B positions.</p>'
            +''.join(controls+panels)+
            '<small>LaLand-V2 · Seed 42 · Step 11,778 · Same final 256 targets in each text · '
            'All figures are development estimates.</small></main></html>\n')


if __name__ == "__main__":
    print(html() if argv[1:] == ["--html"] else svg(), end="")
