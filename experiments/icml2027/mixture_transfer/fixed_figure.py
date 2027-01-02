"""Pointwise loss intervals for the common-state reader transfer."""
from html import escape
from sys import argv

from .fixed import ARM, DOMAINS, entries, verify, decompose
from .figure import INK, SOFT, GREEN, GRID, BLUE

ROWS = (("contextual", "Contextual only"),
        ("credit.initial", "Credit, first read"),
        ("plain.final", "Plain, final read"),
        ("confidence.final", "Confidence, final read"),
        ("follow.final", "Follow, final read"))
WIDTH, HEIGHT = 1080, 632


def svg():
    scores, tests = verify(*entries())
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
           f'width="{WIDTH}" height="{HEIGHT}" font-family="DejaVu Sans,sans-serif" '
           'role="img" aria-labelledby="t d">',
           '<title id="t">Loss saved with 75% contextual and 25% Credit after both reads</title>',
           '<desc id="d">The largest gain is against contextual alone. None of the '
           'differences with the other blends reaches 0.01 nats per target.</desc>',
           '<rect width="100%" height="100%" fill="#fff"/>']

    def label(x, y, s, size=14, color=INK, weight=400, at="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{at}">{escape(s)}</text>')

    def line(a, y, b, z, color=GRID, width=1, dashed=False):
        dash = ' stroke-dasharray="5 5"' if dashed else ""
        out.append(f'<path d="M{a} {y} L{b} {z}" fill="none" stroke="{color}" '
                   f'stroke-width="{width}"{dash}/>')

    def x(v):
        return round(277 + v * 17700, 2)

    label(32, 33, "LALAND-V2    /    ONE FROZEN F2 DECODER    /    16K DEVELOPMENT", 13, SOFT, 700)
    label(32, 81, "How much does Credit add?", 31, weight=700)
    label(32, 116, "The selected blend uses 75% contextual and 25% Credit after two external reads.", 16, SOFT)
    label(1048, 77, f"{scores[ARM]:.5f}", 32, GREEN, 700, "end")
    label(1048, 107, "nats per target", 14, SOFT, 400, "end")
    line(32, 138, 1048, 138)
    label(32, 171, "Comparison", 15, weight=700)
    label(277, 171, "Loss reduction in nats per target", 15, weight=700)
    label(850, 171, "Mean", 15, INK, 700, "end")
    label(1048, 171, "Documents won", 15, INK, 700, "end")
    for i in range(6):
        u = .005 * i
        col = "#9f5b19" if i == 2 else GRID
        line(x(u), 201, x(u), 436, col, 1.6 if i == 2 else 1, i == 2)
        label(x(u), 457, f"{u:.3f}", 12, SOFT, 400, "middle")
    label(x(.01)+8, 212, "0.010 threshold", 12, "#93500d", 700)
    for j, (k, name) in enumerate(ROWS):
        test = tests[ARM + " vs " + k]
        v = test["mean"]
        a, b = test["ci95"]
        color = GREEN if test["meets"] else BLUE
        y = 232 + j*47
        out.append(f'<g><title>{name} · {v:.6f} [{a:.6f}, {b:.6f}]</title>')
        label(32, y+5, name, 15, INK, 700 if j == 0 else 400)
        line(x(a), y, x(b), y, color, 2.5)
        for at in (a, b):
            line(x(at), y-6, x(at), y+6, color, 2)
        out.append(f'<circle cx="{x(v)}" cy="{y}" r="6" fill="{color}" stroke="white"/>')
        label(850, y+5, f"+{v:.5f}", 15, color, 700, "end")
        label(1048, y+5, f"{test['wins']} / 64", 15, INK, 400, "end")
        out.append("</g>")
    line(32, 481, 1048, 481)
    fraction = decompose(scores)["plain.final"][2]
    label(32, 528, f"{fraction:.1%}", 31, GREEN, 700)
    label(168, 512, "of the observed gain over contextual alone is already present with Plain.", 16, INK, 700)
    label(168, 540, "All four blends use the same mixture fractions. Changing the head has a smaller effect.", 15, SOFT)
    line(32, 566, 1048, 566)
    label(32, 591, "Whiskers show paired pointwise 95% intervals across the same 64 documents. "
          "The dashed line marks the minimum practical gain.", 13, SOFT)
    label(32, 615, "One seed   ·   16,384 predictions   ·   A document win means lower average loss. "
          "These counts do not measure top-one accuracy.", 13, SOFT)
    return "\n".join(out + ["</svg>"]) + "\n"


def html():
    scores, tests = verify(*entries())
    style = ["*{box-sizing:border-box}body{font:16px/1.6 system-ui;color:#102837;"
             "max-width:1130px;margin:auto;padding:1rem}svg{display:block;width:100%;height:auto}"
             "input{margin:0 .4rem .7rem 0;accent-color:#007560}label{margin-right:1rem}"
             "output{display:none;border-top:1px solid #abbec7;padding:1rem 0;margin-top:1rem}"
             "td,th{padding:.3rem 1rem;text-align:right;font-variant-numeric:tabular-nums}"
             "th:first-child{text-align:left}tr:nth-child(even){background:#edf5f6}"
             "h1{font-size:1.2rem}h2{font-size:1.1rem}input:checked+label{color:#006755;font-weight:650}"]
    tags, panes = [], []
    for j, (k, name) in enumerate(ROWS):
        t = tests[ARM + " vs " + k]
        a, b = t["ci95"]
        style.append(f"#r{j}:checked~#p{j}{{display:block}}")
        checked = " checked" if k == "plain.final" else ""
        tags.append(f'<input id="r{j}" type="radio" name="reader"{checked}>'
                    f'<label for="r{j}">{escape(name)}</label>')
        table = "".join(f"<tr><th>{d}</th><td>{t['domains'][str(i)]:+.6f}</td></tr>"
                        for i, d in enumerate(DOMAINS))
        panes.append(f'<output id="p{j}"><h2>Credit blend compared with {escape(name)}</h2>'
                     f"<p>Mean loss fell from {scores[k]:.6f} to {scores[ARM]:.6f}. "
                     f"The paired gain is {t['mean']:.6f} nats [{a:.6f}, {b:.6f}]. "
                     f"Adjusted p = {t['adjusted']:.6f}. The gain after omitting the best document "
                     f"is {t['without_best']:.6f}.</p><table><thead><tr><th>Domain</th>"
                     f"<th>Mean gain</th></tr></thead><tbody>{table}</tbody></table></output>")
    return ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>LaLand-V2 · Fixed weights</title><style>' + "".join(style) + "</style><body>"
            + svg() + "<h1>Compare the four domains</h1>" + "".join(tags) + "".join(panes)
            + "<p>Every domain contains sixteen familiar development documents. The adjusted "
            "probabilities account for all 18 comparisons and the two planned groups. The 0.01 "
            "threshold applies to the overall effect.</p></body></html>\n")


if __name__ == "__main__":
    print(html() if argv[1:] == ["--html"] else svg(), end="")
