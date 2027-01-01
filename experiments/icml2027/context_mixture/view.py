"""Build an offline inspection page from checked aggregate evidence."""

from hashlib import sha256
import json
import math

from table import HERE, IDENTITIES, check, read, render

STYLES = """
*{box-sizing:border-box}
:root{color-scheme:light;--ink:#182942;--muted:#485c70;--line:#d2ddd8;--green:#006955;--pale:#ddf4e9}
body{margin:0;background:#f6f7f4;color:var(--ink);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1128px;margin:auto;padding:36px clamp(14px,3vw,40px)}
h1,h2,h3,p{margin:0}h1{font:600 clamp(28px,4.8vw,50px)/1.12 Georgia,serif;letter-spacing:-.03em;margin:14px 0}
h2{font-size:21px;margin-bottom:6px;letter-spacing:-.03em}h3{font-size:15px;font-weight:650}
.kicker{font-size:12px;letter-spacing:.13em;color:var(--green);font-weight:750;text-transform:uppercase}
p,.fine{color:var(--muted);font-size:14px}.fine{font-size:13px}header p{font-size:16px;max-width:800px}
nav{margin:28px 0 14px;font-size:14px;font-weight:700}
input{position:absolute;opacity:0;width:1px;height:1px}
label{display:inline-block;cursor:pointer;border:1px solid #b8c7c1;padding:8px 14px;margin:0 6px 8px 0;border-radius:8px;font-weight:630;font-size:14px;background:white}
label:hover{border-color:var(--green)}input:checked+label{color:white;background:var(--ink);border-color:var(--ink)}
input:focus-visible+label,summary:focus-visible{outline:3px solid #c45415;outline-offset:3px}
section{display:none;margin:10px 0 24px}
.meta{color:var(--muted);font-size:14px;display:flex;justify-content:space-between;gap:6px 24px;flex-wrap:wrap;margin-bottom:14px}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
article,details{background:white;border:1px solid var(--line);padding:clamp(16px,2vw,24px);border-radius:14px}
article strong{display:block;font:600 36px/1.2 Georgia,serif;margin:16px 0 2px}
.axis{position:relative;height:26px;margin:20px 0 4px;border-bottom:1px solid var(--line);color:var(--muted);font-size:12px}
.axis span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.axis span:first-child{transform:none}.axis span:last-child{transform:translateX(-100%)}
.row{padding:6px 0 10px}.track{height:24px;position:relative;background:#f4f6f8;border-radius:4px;margin:5px 0}
.track i,.track b,.track em{position:absolute;top:50%;transform:translateY(-50%)}
.track i{height:100%;border-left:1px dashed #6c7f93}.track b{height:5px;border-radius:6px;background:var(--bar)}
.track em{height:13px;width:13px;border:2px solid #fff;border-radius:50%;background:var(--bar);transform:translate(-50%,-50%)}
.yes{--bar:var(--green)}.no{--bar:#9b4616}.unsure{--bar:#556c88}
.stat{margin-top:12px;padding-top:12px;border-top:1px solid var(--line)}
details{margin-top:18px}summary{cursor:pointer;font-weight:650}details h3{margin-top:20px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}
td,th{padding:10px 8px;border-bottom:1px solid var(--line)}th{font-weight:630}th:first-child,td:first-child{text-align:left}
aside{border-left:4px solid var(--green);padding:14px 18px;background:var(--pale);margin:16px 0;color:#1d443a;font-size:14px}
footer p+p{margin-top:10px}code{font-size:12px;overflow-wrap:anywhere}
@media(max-width:780px){.pair{grid-template-columns:1fr}main{padding-top:22px}}
@media print{body{background:white}main{padding:0}input,label,nav,details{display:none}article{break-inside:avoid}.pair{grid-template-columns:repeat(2,1fr)}}
"""

LABELS = ("F2 gain over 4K", "F2 gain over full context", "Extra gain over 4K for F2 vs F1")


def signed(n):
    return f"{n:+.5f}".replace("-", "−")


def bar(row, label, point):
    value = row["mean"]
    left, right = row["simultaneous"]
    kind = "yes" if left > 0 else "no" if right < 0 else "unsure"
    return f"""<div class="row {kind}"><h3>{label}</h3>
    <div class="track" aria-hidden="true"><i style="left:{point(0)}%"></i>
    <b style="left:{point(left)}%;width:{point(right)-point(left)}%"></b>
    <em style="left:{point(value)}%"></em></div>
    <div class="fine">{signed(value)} &nbsp; [{signed(left)}, {signed(right)}]</div></div>"""


def board(p, title, width, axis, point):
    f = p["levels"]["F2"]
    rows = "".join(
        bar(p["comparisons"][key], label, point)
        for key, label in zip(IDENTITIES, LABELS, strict=True)
    )
    return f"""<article><h2>{title}</h2><p>{p['documents']} packed rows · 4,096 vs {width:,} positions</p>
    <strong>{f['mixture']:.5f}</strong><p>F2 mixture loss · 4K {f['short']:.5f} · full {f['full']:.5f}</p>
    {axis}{rows}
    <div class="stat"><h3>Gain over 4K after removing the top three</h3>
    <p>{signed(f['omit_three'])} nats per token</p></div></article>"""


def table(p, title):
    rows = []
    for a in ("F1", "F2", "H1", "H2"):
        f = p["levels"][a]
        rows.append(
            f"""<tr><th scope="row">{a}</th><td>{f['short']:.5f}</td><td>{f['full']:.5f}</td>
        <td>{f['mixture']:.5f}</td><td>{signed(f['gain'])}</td><td>{signed(f['rescue'])}</td>
        <td>{f['wins']}/{f['losses']}/{f['ties']}</td></tr>"""
        )
    return f"""<h3>{title}</h3><div class="scroll"><table aria-label="{title}">
    <thead><tr><th>Reader</th><th>4K loss</th><th>Full loss</th><th>Mixture</th>
    <th>Gain vs 4K</th><th>Gain vs full</th><th>Win / loss / tie vs 4K</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>"""


def page():
    check(render() == (HERE / "TABLES.md").read_text())
    pins = json.loads((HERE / "pins.json").read_bytes())
    items = [read(HERE / f"evidence/step-{n}.json", pins[n]) for n in sorted(pins, key=int)]
    values = [
        x
        for d in items
        for p in d["panels"].values()
        for v in p["comparisons"].values()
        for x in v["simultaneous"]
    ]
    lo = min(-0.01, math.floor((min(values) - 0.002) * 100) / 100)
    hi = max(0.01, math.ceil((max(values) + 0.002) * 100) / 100)

    def point(x):
        return round((x - lo) / (hi - lo) * 100, 4)

    axis = f'<div class="axis"><span style="left:0">{lo:0.2f}</span><span style="left:{point(0)}%">0</span><span style="left:100%">+{hi:.2f} nats</span></div>'
    css = []
    labels = []
    panels = []
    for d in items:
        step = d["step"]
        css.append(f"#s{step}:checked~#card{step}{{display:block}}")
        selected = " checked" if step == items[-1]["step"] else ""
        labels.append(
            f'<input name="step" type="radio" id="s{step}"{selected}><label for="s{step}">{step:,}</label>'
        )
        regular = d["panels"]["ordinary"]
        packed = d["panels"]["constructed"]
        primary = "Primary development endpoint" if step == 11778 else "Interim development reading"
        panels.append(
            f"""<section id="card{step}" aria-label="Step {step:,}">
        <div class="meta"><span>Step {step:,} · {d['positions']/1e9:.3f}B positions · {primary}</span>
        <span>Training seed 42 · 256 targets per row</span></div><div class="pair">
        {board(regular,"Ordinary text",16384,axis,point)}
        {board(packed,"Constructed long histories",d['cap'],axis,point)}</div>
        <details><summary>All readers and sensitivity to context</summary>
        {table(regular,"Ordinary text")}{table(packed,"Constructed long histories")}
        <p class="stat">F1 and H1 take one read. F2 and H2 use two queries. H models split high and low modules. A mixture wins over 4K exactly when the full view wins over 4K on that row, apart from rounding.</p>
        <p class="fine">Verified aggregate SHA-256 · <code>{pins[str(step)]}</code></p>
        </details></section>"""
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>LaLand-V2 · Context length and prediction</title><style>{STYLES}{''.join(css)}</style></head>
<body><main><header><div class="kicker">LaLand-V2 / cycle four / development</div>
<h1>When does extra context help?</h1>
<p>At the start of each suffix the same model gives equal weight to a short and a full view. The view that better predicts the accepted tokens gains weight for the next prediction.</p></header>
<nav>Choose a training step</nav>
{''.join(labels)}{''.join(panels)}
<aside><strong>Read the intervals.</strong> Lower loss is better. Positive gains favor the mixture. The third row compares the improvement over 4K for two reads against the improvement for one. The dashed line marks zero. Boxes show distinct panels with different difficulty.</aside>
<footer><p>Each bar shows a 95% simultaneous band over the three comparisons in that panel, using 10,000 paired resamples within domains. Checkpoints reuse the same packed rows. Uncertainty excludes variation across training seeds and repeated checkpoint selection.</p>
<p>Scoring an observed continuation requires both views. These likelihoods do not measure runtime, planted retrieval or the value of evidence at a particular distance. Step 11,778 on constructed histories is the primary development endpoint.</p>
<p class="fine">Evidence set · <code>{sha256((HERE/'pins.json').read_bytes()).hexdigest()}</code></p></footer>
</main></body></html>"""


if __name__ == "__main__":
    print(page())
