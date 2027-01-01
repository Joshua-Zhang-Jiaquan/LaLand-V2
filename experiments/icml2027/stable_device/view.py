"""Standalone interactive brief for one authenticated pair of generated D2 studies."""
from argparse import ArgumentParser
from html import escape
import json
from pathlib import Path

from diagnostic_summary import load, REQUIRED, SECTIONS, WORK, require
from diagnostic_summary.table import report


def numbers(arithmetic, timing):
    # Recompute both summaries' counts, arithmetic classifications, clocks and intervals.
    report(arithmetic, timing)
    require(arithmetic["passed"] and timing["usable_for_feasibility"])
    r = timing["rates"]
    blocks = r["synchronized"]["block_seconds"]
    require(len(blocks) == 10 and all(x > 0 for x in blocks))
    m = timing["measured_memory"]
    phases = timing["warmup_sections"]
    rows = []
    for k, name in SECTIONS.items():
        share = phases["all"]["phases"][k]["rank_share"]
        half = phases["sensitivity"]["scenarios"][k]["half"]["saved_fraction"]
        rows.append((name, share, half))
    return dict(sync=r["synchronized"], wall=r["wall"], steps=WORK,
                threshold=REQUIRED, memory=m, phases=sorted(rows, key=lambda x: -x[1]))


def page(arithmetic, timing, pins):
    d = numbers(arithmetic, timing)
    sync, mem = d["sync"], d["memory"]
    x = sync["positions_per_second"]
    lo, hi = sync["ci95"]
    limit = WORK / REQUIRED
    saved = 100 * max(0., 1. - x / REQUIRED)
    require(x > REQUIRED/1000)
    busy = mem["mean_busy_fraction"]
    fields = {
        "RATE": f"{x:,.0f}", "WALL": f"{d['wall']['positions_per_second']:,.0f}",
        "INTERVAL": f"{lo:,.0f}–{hi:,.0f}", "USAGE": "n/a" if busy is None else f"{100*busy:.1f}%",
        "MEMORY": f"{mem['allocated_peak_bytes']/2**30:.2f}",
        "RESERVED": f"{mem['reserved_peak_bytes']/2**30:.2f}",
        "BOARD": f"{100*mem['mean_end_board_fraction']:.1f}%",
        "NEED": f"{REQUIRED:,}", "SECONDS": f"{sync['seconds']/100:.3f}",
        "LIMIT": f"{limit:.3f}", "SAVE": f"{saved:.1f}%",
        "OUTCOME": ("The full interval falls below the four-student reference."
                    if hi < REQUIRED else "Compare the interval with the four-student reference."),
        "TRACE": "".join(
            f"<tr><td>{21+10*i}–{30+10*i}</td><td>{a/10:.3f}</td>"
            f"<td>{10*WORK/a:,.0f}</td><td>{10*WORK/b:,.0f}</td></tr>"
            for i, (a, b) in enumerate(zip(sync["block_seconds"],
                                          d["wall"]["block_seconds"], strict=True))),
        "BREAKDOWN": "".join(
            f'<tr><td>{escape(name)}</td><td><div class="share">'
            f'<b style="width:{100*share:.3f}%"></b><span>{100*share:.2f}%</span>'
            f'</div></td><td>{100*half:.2f}%</td></tr>' for name, share, half in d["phases"]),
        "PINS": "<br>".join(escape(str(pin)) for pin in pins),
        "DATA": json.dumps([x, REQUIRED, WORK], allow_nan=False),
    }
    html = HTML
    for k, v in fields.items():
        marker = "@"+k+"@"
        require(marker in html)
        html = html.replace(marker, v)
    return html


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LaLand V2 · A 131K update on eight H100s</title>
<style>
:root{font-family:system-ui,sans-serif;color:#162b35;background:#f5f5f0;line-height:1.5;font-variant-numeric:tabular-nums;--sea:#006e6c;--rust:#994722}
*{box-sizing:border-box}body{margin:0}main{max-width:1060px;margin:auto;padding:2rem clamp(16px,4vw,50px) 4rem}
header{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;letter-spacing:.09em;font-size:.77rem;font-weight:700;text-transform:uppercase;color:var(--sea)}
h1{font-size:clamp(2rem,5vw,3.6rem);font-weight:640;line-height:1.07;letter-spacing:-.04em;margin:1.6rem 0 .8rem}
h2{font-size:1.18rem;line-height:1.24;margin:.3rem 0 1rem}p{max-width:75ch;margin:.8rem 0}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}
.score{display:grid;grid-template-columns:1fr 1fr 1fr;border-block:1px solid #9fb4b2;padding:1.1rem 0;margin:2rem 0;gap:1rem}
.score strong{display:block;font-size:clamp(1.6rem,4vw,2.75rem);line-height:1.25;letter-spacing:-.035em;color:var(--sea)}
.score div:last-child strong{color:var(--rust)}.note,.score span,details,footer{font-size:.86rem;color:#405965}
section,details{min-width:0;padding:clamp(14px,2vw,25px);border-radius:12px;background:white;border:1px solid #d7dedb}
section+details,details{margin-top:1rem}small{display:block;color:var(--sea);font-size:.75rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;margin:0 0 .7rem}
table{width:100%;border-collapse:collapse;font-size:.87rem}td,th{text-align:right;padding:.6rem .25rem;border-block-end:1px solid #e4e9e6}
td:first-child,th:first-child{text-align:left}th{font-size:.78rem;font-weight:650;color:#405965}
.share{min-width:7em;position:relative;text-align:right}.share b{height:.42rem;left:0;position:absolute;top:.5rem;background:#9fd6ce}
.share span{position:relative;background:white;padding-left:.3rem}footer{margin-top:1.2rem;overflow-wrap:anywhere}summary{cursor:pointer;font-weight:650}
label{font-size:.92rem;font-weight:600;display:flex;justify-content:space-between;gap:6px}input{width:100%;accent-color:var(--sea);margin:.9rem 0;cursor:ew-resize}
.readout{font-size:1.18rem;font-weight:650;color:var(--sea)}.bar{height:1rem;position:relative;background:#ecf1ee;margin:1rem 0;border-radius:5px}
.bar i{display:block;background:var(--sea);height:100%;border-radius:5px}.bar b{background:var(--rust);position:absolute;width:3px;height:1.7rem;top:-.35rem}
button{font:inherit;font-size:.82rem;padding:.48rem .8rem;border-radius:7px;border:1px solid #94b3ad;background:white;color:#11423e;cursor:pointer}
button:hover,button:focus{background:#e6f5f1}button+button{margin-left:.3rem}.scenario{background:#fafffc}
@media(max-width:740px){.grid{grid-template-columns:1fr}.score{grid-template-columns:1fr 1fr}.score>div:first-child{grid-column:1/-1}td,th{padding:.47rem .12rem}}
@media print{.grid{display:block}section{break-inside:avoid;margin:1rem 0}button,input{display:none}}
</style></head><body><main>
<header><span>LaLand V2 &nbsp; / &nbsp; D2</span><span>Generated inputs · 8 H100s · seed 42</span></header>
<h1>Can a 131K update fit the budget?</h1>
<p>@OUTCOME@ After 20 warmups, the two-step state model took <strong>@SECONDS@ s</strong>
per synchronized update. The four-student reference allows <strong>@LIMIT@ s</strong>
if all four sustain the same rate at this width.</p>
<div class="score">
<div><strong>@RATE@</strong>positions/s<br><span>95% interval @INTERVAL@</span></div>
<div><strong>@NEED@</strong>reference rate<br><span>Positions/s per eight-card worker</span></div>
<div><strong>@SAVE@</strong>time reduction<br><span>To match the reference</span></div>
</div>
<div class="grid">
<section class="scenario"><small>Explore a hypothetical speedup</small>
<h2>How much time must we save?</h2>
<label for="cut">Cut in total update time <output id="fraction">0%</output></label>
<input id="cut" type="range" min="0" max="75" step=".1" value="0">
<div class="readout" id="rate" aria-live="polite">@RATE@ positions/s</div>
<div class="bar" aria-hidden="true"><i id="fill"></i><b id="mark"></b></div>
<p class="note" id="gap">The marker shows the required rate.</p>
<button type="button" id="match">Reach reference</button><button type="button" id="reset">Reset</button>
<p class="note">The slider changes total time with 2,097,152 positions held fixed.
It cannot predict any one optimization. Other students and 262K remain unmeasured.</p></section>
<section><small>Time per rank · warmup 9–16</small>
<h2>Where time went</h2>
<table><thead><tr><th>Stage</th><th>Share of time</th><th>Saving if halved</th></tr></thead>
<tbody>@BREAKDOWN@</tbody></table>
<p class="note">The last column recalculates the slowest rank after changing one stage.
Overlap may change. These savings cannot be added.</p></section>
<section><small>Measured updates 21–120</small><h2>Device activity and memory</h2>
<table><tbody><tr><td>Sampled GPU busy</td><td>@USAGE@</td></tr>
<tr><td>Mean board usage at step end</td><td>@BOARD@</td></tr>
<tr><td>Peak allocated</td><td>@MEMORY@ GiB</td></tr>
<tr><td>Peak reserved</td><td>@RESERVED@ GiB</td></tr></tbody></table>
<p class="note">A busy sample can include time waiting for memory. It does not give the
fraction of peak matrix throughput. Board readings can miss brief spikes.</p></section>
<section><small>Interpretation</small><h2>What this run establishes</h2>
<p>All five numerical comparisons passed. The first two updates reproduced
the strict arithmetic reference. Wall throughput was @WALL@ positions/s
including work between updates.</p>
<p class="note">The 95% interval resamples ten consecutive ten-update blocks
from one run. It reflects timing variation within that run. This benchmark
uses generated tokens and a fresh frozen teacher. It supplies zero training
credit and no language-quality measurement.</p></section>
</div><details><summary>Inspect the ten timing blocks</summary>
<table><thead><tr><th>Updates</th><th>Sync s/step</th><th>Sync pos/s</th><th>Wall pos/s</th></tr></thead>
<tbody>@TRACE@</tbody></table></details>
<footer>Original arithmetic and timing SHA-256 digests, in that order<br><code>@PINS@</code></footer>
<script>
const [base,goal,positions]=@DATA@
const get=id=>document.getElementById(id)
const range=get("cut")
const fmt=n=>Math.round(n).toLocaleString("en-US")
const needCut=Math.max(0,Math.ceil(1000*(1-base/goal))/10)
const scale=Math.max(base*4,goal*1.12,base/(1-needCut/100))
const draw=()=>{
 const cut=Number(range.value), rate=base/(1-cut/100)
 get("fraction").textContent=cut.toFixed(1)+"%"
 get("rate").textContent=fmt(rate)+" positions/s · "+(positions/rate).toFixed(3)+" s"
 get("fill").style.width=100*rate/scale+"%"
 get("mark").style.left=100*goal/scale+"%"
 get("gap").textContent=fmt(Math.abs(goal-rate))+" positions/s "+(rate<goal?"below":"above")+" the reference marker."
}
range.max=String(Math.max(75,needCut))
range.oninput=draw
get("match").onclick=()=>{range.value=needCut;draw()}
get("reset").onclick=()=>{range.value=0;draw()}
draw()
</script></main></body></html>"""


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    for key in ("arithmetic", "timing"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--timing-sha256", required=True)
    args = cli.parse_args()
    print(page(load(args.arithmetic, args.sha256), load(args.timing, args.timing_sha256),
               [args.sha256, args.timing_sha256]))
