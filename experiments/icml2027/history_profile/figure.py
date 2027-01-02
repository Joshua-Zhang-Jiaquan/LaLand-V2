"""Measured history effects and repeat distances from the two public aggregates."""

from html import escape
from sys import argv

from .report import GROUPS, GROUP_NAMES, get

INK, SOFT, GRID = "#142f41", "#475f71", "#dae3e9"
GREEN, AMBER, BLUE = "#007260", "#a34713", "#355db1"
WIDTH, HEIGHT = 1120, 764
OPTIONS = (("Contextual", 5, 1), ("Index at 4K", 0, 3), ("Index at 16K", 1, 4),
           ("Model at 16K index", 2, 5))
LABELS = ("Full contextual reader", "Index with 4K model", "Index with 16K model",
          "Model with 16K index")


def num(v, places=5):
    return f"{v:+.{places}f}".replace("-", "−")


def page(a, b, model="F2", panel=0):
    assert model in ("F1", "F2") and 0 <= panel < len(OPTIONS)
    base = 6 if model == "F2" else 0
    rows = [a["histories"]["effects"][base + j] for _, j, _ in OPTIONS]
    split = b["profile"]["effects"][base + OPTIONS[panel][2]]
    focus = rows[panel]
    assert abs(focus["mean"]-split["gain"]) < 1.e-12
    uid = model+str(panel)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
           f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="DejaVu Sans,sans-serif" '
           f'role="img" aria-labelledby="t{uid} d{uid}">',
           f'<title id="t{uid}">Where the extra 12K positions help {model}</title>',
           f'<desc id="d{uid}">Extending the lookup helps at both model widths. The lower panel '
           f'breaks down the change for {LABELS[panel].lower()} by last prior occurrence.</desc>',
           '<rect width="100%" height="100%" fill="#ffffff"/>']

    def label(x, y, s, size=15, color=INK, weight=400, at="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{at}">{escape(s)}</text>')

    def line(a, y, b, z, color=GRID, thick=1):
        out.append(f'<path d="M{a} {y} L{b} {z}" fill="none" stroke="{color}" '
                   f'stroke-width="{thick}"/>')

    def x(v):
        return round(348 + 1680*v, 2)

    def p(v):
        return round(431 + 3720*v, 2)

    label(33, 34, f"LALAND-V2     /     {model}     /     64 DEVELOPMENT TEXTS     /     16,384 PREDICTIONS",
          13, SOFT, 700)
    label(32, 78, "Where do the extra 12K positions help?", 31, weight=700)
    label(33, 111, "Loss at 4K minus loss at 16K for the input that changes. Positive values favor more history.",
          16, SOFT)
    line(33, 137, 1087, 137)
    label(33, 166, "What changes", 14, SOFT, 700)
    label(305, 166, "Gain in nats per target", 14, SOFT, 700)
    label(883, 166, "Mean", 14, SOFT, 700, "end")
    label(1087, 166, "Joint 95% interval", 14, SOFT, 700, "end")
    for i in range(6):
        v = .05 * i
        line(x(v), 182, x(v), 356, GRID if i else "#879ba6", 1 if i else 1.5)
        label(x(v), 377, f"{v:.2f}", 12, SOFT, at="middle")
    for i, row in enumerate(rows):
        center = row["mean"]
        lo, hi = row["simultaneous"]
        assert -.025 <= lo <= center <= hi < .25
        y = 205 + 43*i
        color = GREEN if lo > 0 else BLUE
        name = LABELS[i]
        bold = 700 if i == panel else 400
        if i == panel:
            line(19, y-11, 19, y+11, color, 4)
        label(33, y+5, name, 15, INK, bold)
        line(x(lo), y, x(hi), y, color, 2.5)
        for at in (lo, hi):
            line(x(at), y-6, x(at), y+6, color, 2)
        out.append(f'<circle cx="{x(center)}" cy="{y}" r="6.5" fill="{color}" stroke="#fff" />')
        label(883, y+5, num(center), 15, color, 700, "end")
        label(1087, y+5, f"[{num(lo, 4)}, {num(hi, 4)}]", 14, INK, bold, "end")
    line(33, 396, 1087, 396)
    label(33, 434, LABELS[panel] + "   ·   How much each group contributes", 20, weight=700)
    label(33, 466, "Last occurrence of target", 14, SOFT, 700)
    label(303, 466, "Targets", 14, SOFT, 700, "end")
    label(431, 466, "Contribution to the overall mean", 14, SOFT, 700)
    label(935, 466, "Contribution", 14, SOFT, 700, "end")
    label(1087, 466, "Within group", 14, SOFT, 700, "end")
    line(p(0), 480, p(0), 650, "#879ba6", 1.5)
    for j, k in enumerate(GROUPS):
        v = split["groups"][k]
        y = 504+41*j
        g = v["contribution"]
        color = GREEN if g > 0 else AMBER
        assert -.025 < g < .105 and v["targets"] > 0
        label(33, y+5, GROUP_NAMES[j], 15)
        label(303, y+5, f'{v["targets"]:,}', 15, at="end")
        out.append(f'<rect x="{p(min(g, 0))}" y="{y-7}" width="{abs(p(g)-p(0)):.3f}" '
                   f'height="14" fill="{color}"/>')
        label(935, y+5, num(g), 15, color, 700, "end")
        label(1087, y+5, num(v["gain"]), 15, INK, at="end")
    line(33, 666, 1087, 666)
    label(33, 695, "Joint intervals cover 12 comparisons using 20,000 paired resamples. "
          "The contextual row extends both inputs.", 14, SOFT)
    label(33, 719, "The other rows use calibrated copy. The lower panel groups targets after prediction. "
          "Repeat distance alone cannot prove retrieval.", 14, SOFT)
    label(33, 743, "Across boundary means outside the visible crop but at most 4,096 positions back. "
          "One training seed and familiar texts.", 14, SOFT)
    return "\n".join(out+["</svg>"])+"\n"


def svg():
    return page(*get())


def html():
    data = get()
    tabs = [(m, j) for m in ("F2", "F1") for j in range(4)]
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
                        f'<label for="{key}">{m} · {OPTIONS[panel][0]}</label>')
        if i == 3:
            controls.append("<br>")
        panels.append(f'<output id="data{i}" for="{key}">{page(*data,m,panel)}</output>')
    return ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>LaLand-V2 · History comparison</title><style>'+css+'</style>'
            '<main><h1>Compare neural history and lookup history</h1>'
            '<p>Select a model and a change to see which targets gained or lost. F1 and F2 trained '
            'separately with one and two neural queries. Both trained for 10B positions.</p>'
            +''.join(controls+panels)+
            '<small>LaLand-V2 · Seed 42 · Step 11,778 · Same final 256 targets in each text · '
            'All figures are development estimates.</small></main></html>\n')


if __name__ == "__main__":
    print(html() if argv[1:] == ["--html"] else svg(), end="")
