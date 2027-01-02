"""Build a self-contained development report and a compact CSV of paired estimates."""
from csv import writer
from html import escape
from io import StringIO
from pathlib import Path
from argparse import ArgumentParser

from backoff_shared.table import verify as common
from backoff_state.table import verify as history

FOLDER = Path(__file__).resolve().parent.parent
SHORT = "9428bba6bc7bb89b90e02a8a343a67aa88912eca668acde22216d8b1747fcbe3"
LONG = "95233e82803a5dc6ed2d749cf9ebc70291dc45ae9ecacbc2ab54b2204db2b98b"
READERS = ("F1", "F2", "H1", "H2", "Qwen")
REGIONS = dict(mean="All four", english="English", chinese="Chinese", math="Math", qa="QA")
LABELS = {"F1":"F1", "F2":"F2", "H1":"H1", "H2":"H2", "Qwen":"Qwen3.5-4B"}
CONTROLS = dict(base="Four-token key", fixed="Fixed prior", buffer="Recent history", exchange="Swapped opening")
RULES = dict(base="Native", posterior="Online", keyed="Keyed", fixed="Fixed", adaptive="Adaptive")
ROOT = "https://github.com/Joshua-Zhang-Jiaquan/LaLand-V2/tree/codex/laland-v2-icml2027/experiments/icml2027/"


def inputs():
    small = common(FOLDER/"backoff_shared/result.json", SHORT)
    wide = history(FOLDER/"backoff_state/result.json", LONG)
    if small["step"] != wide["step"] or small["seed"] != wide["seed"]:
        raise ValueError("different checkpoints")
    return small, wide


def records(s, w):
    for k in READERS:
        item = s["readers"][k]
        lvl = item["levels"]
        yield ("4K",LABELS[k],"bits/byte",lvl["keyed"]["mean"],lvl["adaptive"]["mean"],item["gain"])
    obj = w["results"]["all"]
    for k,key in CONTROLS.items():
        lvl = obj["levels"]
        yield ("524K",key,"nats/target",lvl[k]["mean"],lvl["backoff"]["mean"],obj["contrasts"][k])


def export_csv(s, w):
    io = StringIO()
    csv = writer(io,lineterminator="\n")
    csv.writerow(("panel","reader_or_control","unit","reference","adaptive","gain",
                  "joint95_low","joint95_high","paired95_low","paired95_high"))
    for panel,row,u,a,b,t in records(s,w):
        csv.writerow((panel,row,u,a,b,t["mean"],*t["band95"],*t["ci95"]))
    return io.getvalue()


def forest(data, panel, left, right):
    def x(v):
        if not left <= v <= right:
            raise ValueError("interval outside axis")
        return 100*(v-left)/(right-left)
    zero = x(0)
    unit = "bits per byte" if panel=="4K" else "nats per target"
    out = [f'<div class="forest" style="--zero:{zero:.8f}%">',
           f'<div class="plot labels"><span>Reference</span><div class="axis"><span>{left:+.2f}</span>'
           f'<span>{right:+.2f}</span><b>0</b></div><span>Gain in {unit}</span></div>']
    for tag, name, _, a,b,t in data:
        if panel != tag:
            continue
        lo,hi = t["band95"]
        v = t["mean"]
        kind = "good" if lo>0 else "neutral"
        title=f"{name} · reference {a:.6f} · adaptive {b:.6f}"
        out.append(f'<div class="plot {kind}" title="{escape(title)}"><span>{escape(name)}</span>'
                   f'<div class="track" aria-hidden="true"><i style="left:{x(lo):.8f}%;'
                   f'width:{x(hi)-x(lo):.8f}%"></i><b style="left:{x(v):.8f}%"></b></div>'
                   f'<span><strong>{v:+.5f}</strong> <small>[{lo:+.5f}, {hi:+.5f}]</small></span></div>')
    return "".join(out)+"</div>"


def methods(s):
    def estimate(row,k):
        return row["mean"] if k=="mean" else row["by_domain"][k]
    parts=[]
    for tag,label in REGIONS.items():
        rows=[f'<section id="rows-{tag}" class="data"><table><caption>{label} · bits per UTF-8 target byte, lower is better</caption>',
              '<thead><tr><th scope="col">Reader</th>']
        rows.extend(f'<th scope="col">{x}</th>' for x in RULES.values())
        rows.append('<th scope="col">Keyed − adaptive</th></tr></thead><tbody>')
        for k in READERS:
            x=s["readers"][k]
            values = [estimate(x["levels"][rule],tag) for rule in RULES]
            rows.append(f'<tr><th scope="row">{LABELS[k]}</th>')
            for j,v in enumerate(values):
                style=' class="best"' if v==min(values) else ''
                rows.append(f'<td{style}>{v:.5f}</td>')
            rows.append(f'<td>{values[2]-values[4]:+.5f}</td></tr>')
        rows.append("</tbody></table></section>")
        parts.append("".join(rows))
    return "".join(parts)


STYLE = """
*{box-sizing:border-box}
:root{color-scheme:light;--ink:#102a37;--pale:#f5f5f0;--rule:#dce3df;--teal:#126651;--muted:#53656c}
body{margin:0;background:var(--pale);color:var(--ink);font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1060px;margin:auto;padding:38px 30px 58px}
header{display:flex;justify-content:space-between;text-transform:uppercase;letter-spacing:.13em;font-size:12px;font-weight:bold;border-bottom:1px solid #9fafac;padding-bottom:17px}
h1,h2,h3,p{margin:0}h1{font:normal clamp(33px,4.6vw,55px)/1.08 Georgia,serif;letter-spacing:-.035em;max-width:870px;margin:28px 0 16px}
h2{font-size:23px;line-height:1.2;margin:9px 0 11px;letter-spacing:-.02em}h3{font-size:18px;letter-spacing:-.01em;margin:18px 0 5px}
p{max-width:820px;color:#344e57}a{color:var(--teal);text-underline-offset:3px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:#bdd0cb;border-radius:10px;overflow:hidden;margin:25px 0}
.tile{background:#163643;color:#fafffd;padding:20px 24px}.tile strong{display:block;font:normal 36px/1.25 Georgia;color:#a7edcc}
.tile em{font-size:13px;font-style:normal;color:#d9e7e3}
.box{padding:24px 30px;background:white;border:1px solid #d5dfdc;border-radius:12px;margin:20px 0 0}
.eyebrow{font-size:12px;text-transform:uppercase;font-weight:bold;letter-spacing:.11em;color:var(--teal)}
.forest{margin:19px 0}.plot{display:grid;grid-template-columns:162px 1fr 278px;align-items:center;gap:22px;min-height:46px;border-top:1px solid var(--rule);font-variant-numeric:tabular-nums}
.plot>span:first-child{font-weight:600}.plot>span:last-child{text-align:right}.plot small{font-size:13px;color:var(--muted)}
.good strong{color:var(--teal)}.neutral strong{color:#685445}
.axis,.track{position:relative;height:100%}.axis{display:flex;justify-content:space-between;align-items:center}
.axis b,.track b,.track i{position:absolute;top:50%}.axis b{left:var(--zero);transform:translate(-50%,-50%)}
.track:before{content:"";position:absolute;top:0;bottom:0;left:var(--zero);border-left:1px dashed #738483}
.track i{height:4px;background:currentColor;border-radius:4px;transform:translateY(-50%)}
.track b{border:2px solid white;background:currentColor;border-radius:50%;height:15px;width:15px;transform:translate(-50%,-50%)}
.good .track{color:#168463}.neutral .track{color:#ae7b51}
.labels{font-size:13px;color:var(--muted);border:0;min-height:32px}.note{font-size:14px;color:var(--muted)}
details{border-top:1px solid var(--rule);margin-top:18px;padding-top:13px}summary{font-weight:600;cursor:pointer}details p{font-size:15px;margin-top:9px}
fieldset{border:0;margin:18px 0 12px;padding:0;min-inline-size:0}legend{margin-bottom:8px;color:var(--muted);font-size:14px}
input{position:absolute;opacity:0;width:1px;height:1px}
label{display:inline-block;border-radius:6px;background:#eef3f1;padding:7px 13px;margin:0 5px 6px 0;font-size:14px;font-weight:bold;cursor:pointer}
input:checked+label{background:#194f46;color:white}
input:focus-visible+label,summary:focus-visible{outline:3px solid #bb622c;outline-offset:2px}
.data{display:none;overflow:auto;padding-bottom:5px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
caption{text-align:left;font-size:14px;color:var(--muted);padding:7px 0}
th,td{white-space:nowrap;padding:8px 9px;text-align:right;border-bottom:1px solid var(--rule);font-size:15px}
th:first-child{text-align:left;padding-left:0}td.best{color:var(--teal);background:#e6f6ed;font-weight:700}thead{background:#fff}
footer{font-size:13px;color:var(--muted);margin-top:24px}
@media(max-width:820px){.plot{grid-template-columns:135px 1fr 190px;gap:10px;min-height:55px}
.plot small{display:block}.tiles{grid-template-columns:1fr}.tile{padding:13px 22px}.tile strong{font-size:28px;display:inline;margin-right:10px}.tile em{display:block}
main{padding:24px 15px}.box{padding:21px 17px}header{font-size:10px}}
@media(max-width:600px){.plot{grid-template-columns:128px auto;row-gap:1px;padding:8px 0}
.plot .track,.axis{grid-column:1/-1;grid-row:2;min-height:28px}.plot>span{font-size:14px}.plot small{font-size:12px}
header{flex-wrap:wrap;gap:6px}h2{font-size:21px}.tile em{font-size:12px}}
@media print{body{background:white}main{padding:0}.box,.forest,.data{break-inside:avoid}.tiles{color:black}.tile,.tile strong,.tile em{color:black;background:white}label,legend{display:none}}
""" + "".join(f"#pick-{k}:checked~#rows-{k}{{display:block}}" for k in REGIONS)


def render(s,w):
    rows = list(records(s,w))
    def toggle(tag, name):
        checked = " checked" if tag == "mean" else ""
        return (f'<input type="radio" name="domain" id="pick-{tag}"{checked}>'
                f'<label for="pick-{tag}">{name}</label>')
    choices = "".join(toggle(tag, name) for tag, name in REGIONS.items())
    counts = [sum(p == panel and t["band95"][0]>0 for p, *_, t in rows)
              for panel in ("4K","524K")]
    if counts != [4,1] or s["gaps"]["adaptive"]["mean"] <= 0:
        raise ValueError("the interpretation requires review")
    a = s["readers"]["F2"]
    b = w["results"]["all"]["contrasts"]["base"]
    g = s["gaps"]["adaptive"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Short keys and distant history · LaLand V2</title><style>{STYLE}</style></head>
<body><main>
<header><span>LaLand V2 &nbsp; / &nbsp; Memory study</span><span>Development &nbsp; · &nbsp; 1 January 2027</span></header>
<h1>Short keys help predict the next token. How much history matters?</h1>
<p>When the last four token IDs have no earlier match, a sparse index looks up the last one, two and three IDs.
The shorter matches improve F2’s loss on both panels. The experiment with 524K positions leaves the
value of the distant opening unresolved.</p>
<div class="tiles">
<div class="tile">F2 gain on shared text<strong>{a["gain"]["mean"]:+.5f}</strong><em>Bits per byte · 16 texts</em></div>
<div class="tile">F2 gain on packed text<strong>{b["mean"]:+.5f}</strong><em>Nats per target · 40 histories</em></div>
<div class="tile">F2 loss above Qwen3.5-4B<strong>{g["mean"]:+.5f}</strong><em>Bits per byte · same adaptive rule</em></div>
</div>
<p class="note">Each point shows reference loss minus adaptive loss. Positive values favor the adaptive rule.
Intervals cover the comparisons in each panel jointly at 95%. Teal intervals lie above zero.
The two panels use different units and samples.</p>
<section class="box"><div class="eyebrow">01 &nbsp; / &nbsp; Shared 4K texts</div>
<h2>All four LaLand readers gain. The Qwen result is uncertain.</h2>
<p>Each reader predicts the same 256 targets per text, starting with a 3,840-token prefix.
Each comparison uses that reader’s four-token rule as the reference.</p>
{forest(rows, "4K", -.02, .06)}
<p class="note">Four of five joint intervals clear zero. The criterion required all five.
Qwen3.5-4B retains the lowest average loss. The paired 95% interval for the F2 gap is
[{g['ci95'][0]:.5f}, {g['ci95'][1]:.5f}] bits per byte.</p>
<fieldset><legend>Compare the five prediction rules by domain</legend>{choices}{methods(s)}</fieldset>
<p class="note">Shading marks the lowest point estimate per row. Each domain contains four texts. The overall score
weights all four domains equally. Changing the domain updates only the table.</p>
<details><summary>How the rules differ</summary>
<p>Native uses the frozen reader. Online adds a mixture over earlier matches.
Keyed also tracks the positions of matching sequences. Fixed adds three shorter-key predictors
on a four-token miss with constant weights. Adaptive updates those weights after each observed target.
Both start with half the mass on keyed prediction and one sixth on each short-key predictor.</p>
<p>The short-key predictors use at most four recent successors each. The observed token becomes
available only after its prediction. From reset, cumulative adaptive loss can exceed keyed loss
by at most log(2) nats. The bound does not apply to arbitrary spans.</p></details></section>
<section class="box"><div class="eyebrow">02 &nbsp; / &nbsp; Packed 524K histories</div>
<h2>Only the comparison against the four-token rule clears zero</h2>
<p>The F2 neural input stays at 4K. The four-token lookup stays intact. We vary how the extra
short keys use the index. The adaptive rule scores {w['results']['all']['levels']['backoff']['mean']:.5f} nats
per target across 10,240 targets in English and Chinese.</p>
{forest(rows, "524K", -.04, .12)}
<p class="note">One of four joint intervals clears zero. A negative point estimate means the control had
lower observed loss. Neither of the last two comparisons shows a reliable advantage for the intact opening.</p>
<details open><summary>What the controls isolate</summary>
<p>Fixed prior keeps the initial weights throughout. Recent history restricts only the shorter keys to
the last 266,240 positions. Swapped opening exchanges the first 258,048 positions within each pair
for shorter-key retrieval. These controls leave distant access through the original keyed rule unchanged.</p></details>
</section>
<section class="box"><div class="eyebrow">03 &nbsp; / &nbsp; Interpretation</div><h2>Keep the short-key rule as a control</h2>
<p>The evidence supports adding shorter keys to the frozen predictors. It leaves open whether
the learned attention improved, whether older context helps, and how the index affects end-to-end latency.
A 524K index can retrieve from distant text even when the neural reader sees only the last 4K positions.</p>
<details><summary>Uncertainty and scope</summary><p>The panels use 10,000 paired resamples each. The first
resamples whole texts by domain and recomputes byte denominators. The second resamples reciprocal history
pairs. The intervals omit variation across training seeds and repeated development use. Both panels use
frozen LaLand endpoints at step {s["step"]:,}, seed {s["seed"]}. Qwen is the unchanged external reference.</p>
<p><a href="{ROOT}backoff_shared/">Shared-text calculation</a> · <a href="{ROOT}backoff_state/">Packed-text calculation</a></p></details></section>
<footer>LaLand V2 &nbsp; / &nbsp; Cycle four &nbsp; · &nbsp; Exploratory development results &nbsp; · &nbsp; GitHub links require repository access</footer>
</main></body></html>
"""


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("html","csv"))
    fmt = parser.parse_args().format
    import sys
    sys.stdout.buffer.write((render if fmt=="html" else export_csv)(*inputs()).encode("utf-8"))


if __name__ == "__main__":
    main()
