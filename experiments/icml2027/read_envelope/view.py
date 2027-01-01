"""Standalone HTML for four illustrative thresholds. No scripts, network or live data."""

from fractions import Fraction as F
from . import count

WIDTHS = (16384, 65536, 131072, 262144, 524288)
LEVELS = (1, 5, 10, 25)
TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>Fixed linear memory · LaLand-V2</title>
<style>
:root{font:16px/1.5 system-ui,sans-serif;color:#162d42;background:#f3f6f5}
*{box-sizing:border-box}body{margin:0}main{max-width:930px;margin:auto;padding:clamp(16px,4vw,42px)}
header{display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;letter-spacing:.075em;
font-size:.76rem;font-weight:700;text-transform:uppercase;color:#275d65}
h1{font-weight:690;letter-spacing:-.035em;font-size:clamp(1.8rem,4.3vw,2.65rem);line-height:1.12;
max-width:770px;margin:1.1rem 0 .7rem}p{margin:.6rem 0;color:#435a6a;max-width:76ch}
strong{color:#122b44}.control{display:block;margin:1.1rem 0 .4rem;font-size:.85rem;font-weight:630}
label{display:inline-block;cursor:pointer;padding:.48rem .85rem;border-radius:.42rem;
border:1px solid #a3b6bd;margin:0 .2rem .24rem 0;font-weight:600;background:white}
input{position:absolute;inline-size:1px;block-size:1px;overflow:hidden;clip-path:inset(50%)}
input:focus-visible+label{outline:3px solid #d57d28;outline-offset:2px}
input:checked+label{background:#143e52;color:white;border-color:#143e52}
article{margin:1.22rem 0 1rem;background:white;border:1px solid #d7e0e3;padding:clamp(14px,3vw,26px);
border-radius:12px;font-variant-numeric:tabular-nums;display:none}
h2{font-size:clamp(1.12rem,3vw,1.42rem);font-weight:670;line-height:1.32;margin:0}
.key{font-size:.875rem;margin:.3rem 0 .9rem}
.row{display:grid;grid-template-columns:minmax(61px,85px) 1fr 74px minmax(120px,159px);align-items:center;
margin:.8rem 0;gap:12px}.track{height:1.08rem;border-radius:4px;background:#e8eeef;
overflow:hidden}.bar{background:#0c7668;height:100%}.pct{text-align:right;font-weight:660;color:#0c695c}
.num{font-size:.85rem;text-align:right;color:#4c626d}aside{border-top:1px solid #d7e0e3;
margin-top:1.2rem;padding-top:.8rem}small{color:#516676}footer{font-size:.86rem}
@media(max-width:575px){.row{grid-template-columns:65px 1fr 64px;gap:4px}
.num{grid-column:2 / 4}label{font-size:.86rem;padding:.5rem .62rem}main{padding:16px}}
@media print{label,.control{display:none}article{break-inside:avoid}.bar{print-color-adjust:exact}}
@RULES@
</style></head><body><main>
<header><span>LaLand-V2 · 200M reader</span><span>Mathematical bound</span></header>
<h1>How many pages can one linear memory emphasize?</h1>
<p>Imagine giving each background page its own best query. Choose a minimum share of a head’s raw attention. The bars show the largest fraction of pages the bound permits to reach that share, across all heads, slots and repeated queries on one fixed prefix.</p>
<div class="control">Minimum share of one head’s linear attention</div>
@LEVELS@
<div class="control">Pages removed from the linear read for exact attention</div>
@MODES@
@CONTENT@
<footer><p><strong>How to read the bound</strong> &nbsp; A bar at 100% gives no useful restriction. A short bar limits the number of pages capable of receiving a large individual weight. It says nothing about the information carried by a small weight.</p>
<p>The calculation assumes positive additive writes in exact arithmetic at the final 32-token block, 16 tokens per page, two KV heads and 128 features per head. Learned projections, gates, exact attention and pointer outputs lie outside the bound. This is an architectural analysis. It contains no benchmark measurements.</p></footer>
</main></body></html>
"""


def switch(group, key, caption, default):
    name = group + str(key)
    checked = " checked" if key == default else ""
    return (
        f'<input type="radio" name="{group}" id="{name}"{checked}>'
        f'<label for="{name}">{caption}</label>'
    )


def panel(level, k):
    rows = []
    for width in WIDTHS:
        n = (width - 32) // 16 - 3 + k
        cap = count(n, 64, 2, k, F(level, 100), strict=True)
        fraction = cap / n
        rows.append(
            f'<div class="row"><strong>{width:,}</strong>'
            f'<div aria-hidden="true" class="track"><div class="bar" style="width:{fraction:.6%}"></div></div>'
            f'<span class="pct">{fraction:.2%}</span><span class="num">{cap:,} of {n:,} pages</span></div>'
        )
    note = (
        "The latest page stays out. Two additional exclusions can change with every query. This hypothetical relaxation counts a page only when it remains in the linear bank."
        if k
        else "The reader sets aside the latest page and two valid lexical matches once. F2 uses the same remaining pages for both queries."
    )
    return (
        f'<article id="p{level}k{k}"><h2>At 524,288 positions, at most {cap:,} of {n:,} pages can reach {level}%.</h2>'
        f'<p class="key">Upper bound by total context length · each bar spans 0 to 100%</p>'
        + "".join(rows)
        + f"<aside><small>{note}</small></aside></article>"
    )


def render():
    modes = {0: "Fixed pages · F2", 2: "Changing exclusions · hypothetical"}
    rules = []
    panels = []
    for t in LEVELS:
        for k in modes:
            rules.append(
                f"#t{t}:checked ~ #k{k}:checked ~ #p{t}k{k}" + "{display:block}"
            )
            panels.append(panel(t, k))
    return (
        TEMPLATE.replace("@RULES@", "\n".join(rules))
        .replace("@LEVELS@", "".join(switch("t", t, f"{t}%", 10) for t in LEVELS))
        .replace(
            "@MODES@", "".join(switch("k", k, name, 0) for k, name in modes.items())
        )
        .replace("@CONTENT@", "\n".join(panels))
    )


if __name__ == "__main__":
    print(render(), end="")
