"""Draw the registered mixture and display only the supplied aggregate grid."""
from html import escape
from sys import argv

from .audit import ARM, CHOSEN, DOMAINS, convex, reconcile, records

INK = "#102837"
SOFT = "#485f6c"
GRID = "#d8e2e6"
BLUE = "#1c6398"
GREEN = "#007560"
GREY = "#737f99"
W, H = 1080, 622


def svg():
    selection, current, tests = reconcile(*records())
    check = tests[CHOSEN+" vs contextual"]
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
             f'height="{H}" role="img" aria-labelledby="t d" font-family="DejaVu Sans,sans-serif">',
             '<title id="t">Fixed 25 percent Credit plus 75 percent contextual</title>',
             '<desc id="d">The selected mixture improves on contextual in each of four '
             'development domains. Neighboring weights have similar losses.</desc>',
             '<rect width="100%" height="100%" fill="#fff"/>']
    add = items.append

    def text(x, y, s, size=14, color=INK, align="start", bold=False):
        add(f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size}" fill="{color}" text-anchor="{align}" '
            f'font-weight="{700 if bold else 400}">{escape(str(s))}</text>')

    def line(x, y, a, b, color=GRID, width=1, dash=""):
        attr = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<line x1="{x:.3f}" y1="{y:.3f}" x2="{a:.3f}" y2="{b:.3f}" '
            f'stroke="{color}" stroke-width="{width}"{attr}/>')

    text(32, 34, "LALAND-V2    /    F2   16K    /    DEVELOPMENT", 13, SOFT, bold=True)
    text(32, 83, "Two predictions from one frozen decoder", 31, bold=True)
    text(32, 116, "Training-side selection fixed the weight at 25% Credit and 75% contextual.", 17, SOFT)
    text(1044, 77, f'{current[CHOSEN]:.5f}', 32, GREEN, "end", True)
    text(1044, 107, "nats per target", 14, SOFT, "end")
    line(32, 139, 1048, 139)
    text(32, 177, "Loss reduction by Credit weight", 18, bold=True)
    text(32, 201, "Each series uses its own contextual reference. Higher is better.", 13, SOFT)
    for i, (color, name) in enumerate(((BLUE, "64 development documents"), (GREY, "48 selection histories"))):
        x = 36+i*287
        line(x, 230, x+29, 230, color, 3, "6 4" if i else "")
        text(x+38, 235, name, 13, color, bold=True)
    x = lambda k: 90 + 60*k
    y = lambda v: 315 - 2270*v
    for j in (1, 0, -1, -2, -3, -4):
        q = .02*j
        line(x(0), y(q), x(8), y(q), SOFT if not j else GRID, 1.2)
        text(x(0)-10, y(q)+4, f"{q:+.2f}" if j else "0", 12, SOFT, "end")
    for i in range(9):
        text(x(i), 525, f"{12.5*i:g}%", 12, GREEN if i == 2 else SOFT, "middle", i == 2)
    line(x(2), 259, x(2), y(-.08), GREEN, 1.1, "3 3")
    for k, data, color in (("Selection", selection, GREY), ("Development", current, BLUE)):
        values = convex(data, ARM)
        gains = [values[0] - v for v in values]
        for i in range(8):
            line(x(i), y(gains[i]), x(i+1), y(gains[i+1]), color, 2.35, "6 4" if color == GREY else "")
        for i, g in enumerate(gains):
            fill = GREEN if i == 2 else color
            msg = f"{k}, {12.5*i:g}% Credit, loss {values[i]:.6f}, gain {g:+.6f}"
            add(f'<circle cx="{x(i)}" cy="{y(g):.3f}" r="{6 if i == 2 else 4}" '
                f'fill="{fill}" stroke="white" stroke-width="1.5"><title>{msg}</title></circle>')
    text(x(2), 259, "25% selected", 13, GREEN, "middle", True)
    line(613, 164, 613, 532)
    text(646, 177, "Gain at the selected weight", 18, bold=True)
    text(646, 201, "Versus contextual alone, nats per target", 13, SOFT)
    for j, name in enumerate(DOMAINS):
        val = check["domains"][str(j)]
        yc = 248 + j*45
        text(646, yc+5, name, 14, INK)
        line(727, yc, 939, yc, "#e7f1f0", 16)
        line(727, yc, 727+212*val/.03, yc, GREEN, 16)
        text(1043, yc+5, f"+{val:.5f}", 14, GREEN, "end", True)
    line(646, 418, 1044, 418)
    text(646, 458, f"{check['wins']} of 64", 27, GREEN, bold=True)
    text(646, 481, "documents had lower loss", 14, SOFT)
    lo, hi = check["ci95"]
    text(646, 516, f"Mean +{check['mean']:.5f}   ·   95% CI [{lo:.5f}, {hi:.5f}]", 14, INK, bold=True)
    line(32, 551, 1048, 551)
    text(32, 578, "The 37.5% alternative had slightly lower development loss. Its advantage over 25% remains uncertain.", 14, INK)
    text(32, 602, "Reused documents   ·   One training seed   ·   Pointwise interval   ·   No accuracy or serving-cost estimate", 13, SOFT)
    return "\n".join(items + ["</svg>"]) + "\n"


def html():
    sel, test, checks = reconcile(*records())
    a, b = convex(sel, ARM), convex(test, ARM)
    cells = []
    for i, (v, w) in enumerate(zip(a, b, strict=True)):
        title = f"{12.5*i:g}%"
        fields = [f"Credit {title}", f"Selection loss {v:.6f}", f"Development loss {w:.6f}",
                  f"Gain {b[0]-w:+.6f}"]
        checked = " checked" if i == 2 else ""
        cells.append(f'<input id="w{i}" type="radio" name="w"{checked}><label for="w{i}">{title}</label>'
                     '<output>' + "   ·   ".join(fields) + '</output>')
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LaLand-V2 probability mixture</title><style>
body{font:16px system-ui,sans-serif;color:#102837;margin:auto;padding:1.2rem;max-width:1080px}
svg{width:100%;height:auto}fieldset{display:flex;gap:.45rem;flex-wrap:wrap;align-items:center;border:0;background:#f0f6f8;padding:1.2rem}
input{position:absolute;opacity:0;width:1px;height:1px}label{padding:.56rem .8rem;background:white;cursor:pointer}
input:checked+label{color:white;background:#007560}input:focus-visible+label{outline:3px solid #b77913}
output{display:none;order:99;flex-basis:100%;font-variant-numeric:tabular-nums;margin:.6rem 0}
input:checked+label+output{display:block}p{line-height:1.55;color:#425c6b}
</style>""" + svg() + """<fieldset><legend>Explore the measured weights</legend>""" + "".join(cells) + """
</fieldset><p>Each panel scores a different set of histories. Compare weights within the same panel. Selection used 48 training histories and 512 targets each. Development used 64 familiar histories and 256 targets each. The choice was fixed before this development replay.</p>
<p>Loss is the negative log of the combined probability of the accepted token. The two input readers share F2. Their individual top choices do not determine the most likely word under this combination.</p></html>
"""


if __name__ == "__main__":
    print(html() if argv[1:] == ["--html"] else svg(), end="")
