"""Command-line exports. No external requests, scripts or source data."""
from argparse import ArgumentParser
from html import escape

from . import DOMAINS,PINS,READERS,csv_text,estimates,evidence,level_list
from .figure import figure


CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f5;color:#142d40;font:17px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;margin:auto;background:white}
header{background:#142d40;color:#fff;padding:2.6rem 6% 2rem}
section{margin:0 6%;padding:1.6rem 0;border-bottom:1px solid #cfdbdf}
h1{font-size:clamp(1.9rem,5vw,3.2rem);margin:.6rem 0;line-height:1.15;letter-spacing:-.03em}
h2{margin:.2rem 0 .5rem;line-height:1.15;letter-spacing:-.02em}
header b,header p{color:#afe3dc}header b{font-size:.85em;letter-spacing:.07em}
p{max-width:84ch;margin:.7rem 0}.note{color:#435e6b;font-size:.92em}
table{width:100%;border-collapse:collapse;font-size:.94em;min-width:32rem}
th,td{border-bottom:1px solid #e0e8ea;text-align:right;padding:.52rem .32rem;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-weight:600;color:#41596b}
.scroll{overflow:auto}.good{color:#076b5d}.open{color:#884817}
fieldset{border:0;padding:0;margin:1rem 0;min-width:0}legend{font-weight:650;margin-bottom:.45rem}
label{cursor:pointer;display:inline-block;border:1px solid #acbdc3;border-radius:1.2rem;padding:.32rem .75rem;margin:0 .12rem .36rem 0}
input{position:absolute;width:1px;height:1px;opacity:0}
input:checked+label{color:white;background:#086b62;border-color:#086b62}
input:focus-visible+label{outline:3px solid #cc6c26;outline-offset:3px}
.panel{display:none}.row{display:grid;grid-template-columns:12em 1fr 5em;gap:.7rem;align-items:center;padding:.38rem 0}
strong{font-weight:680}.row strong{text-align:right}.bar{height:.82rem;background:#e4ebed}
.bar span{display:block;background:#4c6576;height:100%}.row:last-child .bar span{background:#076b5d}
.row:last-child{color:#076b5d;font-weight:670}summary{cursor:pointer;font-weight:650;color:#076b5d}
details{margin:1.1rem 0}code{font-size:.8em;overflow-wrap:anywhere}
@media(max-width:630px){body{font-size:15px}.row{grid-template-columns:9.5em 1fr 4.7em;gap:.33rem}}
@media print{header{background:white;color:#142d40}header p,header b{color:#086b62}section{break-inside:avoid}body{font-size:12px}}
"""


def wrap(headers,rows):
    cols = "".join(f'<th scope="col">{escape(s)}</th>' for s in headers)
    body = []
    for row in rows:
        body.append("<tr>"+"".join("<td>"+escape(s)+"</td>" for s in row)+"</tr>")
    return ('<div class="scroll" tabindex="0"><table><thead><tr>'+cols+
            '</tr></thead><tbody>'+"".join(body)+'</tbody></table></div>')


def choices(z):
    buttons,panels = [],[]
    for k,name in DOMAINS.items():
        checked = " checked" if k=="mean" else ""
        buttons.append(f'<input type="radio" name="domain" id="{k}"{checked}><label for="{k}">{name}</label>')
        rows = []
        levels = level_list(z,k)
        for title,n in levels:
            rows.append(f'<div class="row"><span>{escape(title)}</span><div class="bar" aria-hidden="true">'
                        f'<span style="width:{n/5.2*100:.5f}%"></span></div><strong>{n:.4f}</strong></div>')
        delta = levels[2][1]-levels[-1][1]
        panels.append(f'<div class="panel {k}">'+ "".join(rows)+
                      f'<p class="note">At fixed neural input, extending the calibrated lookup from 4K '
                      f'to 16K saves {delta:.5f} nats per target for {name.lower()}.</p></div>')
    return '<fieldset><legend>Compare loss by domain</legend>'+"".join(buttons+panels)+'</fieldset>'


def effects(z,lo,hi):
    out = []
    for _,k,d,_,n in list(estimates(z))[lo:hi]:
        l,r = d["band95"]
        wins = d["positive"] if "positive" in d else d["better"]
        out.append((k,f"{d['mean']:+.5f}",f"[{l:+.5f}, {r:+.5f}]",f"{wins}/{n}"))
    return wrap(("Control","Mean gain","Joint 95%","Pair wins"),out)


def page(z):
    a,c,change,far,tails,shared = z
    css = CSS+"".join(f"#{k}:checked~.{k}{{display:block}}" for k in DOMAINS)
    gain = change["effects"]
    support = c["views"]["intact"]["cost"]["supported"]
    extra = []
    for name,key in (("4K versus 16K","crop C minus A"),("Swapped versus intact","swap C minus A")):
        d = gain[key]
        extra.append((name,f"{d['mean']:+.5f}",*[f"[{l:+.5f}, {r:+.5f}]" for l,r in
                     (d["band95"],d["unscaled95"])]))
    report = wrap(("History control","Change","Scaled 95%","Unscaled 95%"),extra)
    table = []
    for k in READERS:
        row = shared["readers"][k]
        vals = row["levels"]
        g = row["gain"]
        l,r = g["band95"]
        table.append(("Qwen3.5-4B" if k=="Qwen" else k,
                      *(f"{vals[v]['mean']:.6f}" for v in ("adaptive","calibrated")),
                      f"{g['mean']:+.5f}",f"[{l:+.5f}, {r:+.5f}]"))
    base = wrap(("Model","Original","Calibrated","Gain","Joint 95%"),table)
    foot = "".join(f"<p>{k}<br><code>{v}</code></p>" for k,v in PINS.items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>LaLand V2 · History and language loss</title><style>{css}</style></head>
<body><main><header><b>LALAND V2 &nbsp; / &nbsp; DEVELOPMENT &nbsp; / &nbsp; 1 JAN 2027</b>
<h1>When does a longer lookup help?</h1>
<p>F2 · 200M parameters · 10B training positions · step 11,778 · seed 42</p></header>
<section><h2>At 16K, earlier text helps</h2>
<p>On 240 documents, calibrated lookup reduced loss from {c['levels']['intact']['mean']:.4f}
to <strong class="good">{c['levels']['calibrated16']['mean']:.4f}</strong> nats per target.
All four domains improved. Lower loss is better.</p>
{choices(z)}
<p>The full neural reader processes the entire prompt. Each sparse reader gives the network
3,840 prompt tokens. Only its lookup reaches farther back. Swapping replaces the opening
with another document’s opening from the same domain.</p>
{effects(z,0,3)}
<p class="note">Positive differences favor calibrated 16K. Intervals cover the original four
registered contrasts together. Each of 120 reciprocal pairs stays intact during resampling.</p>
<details><summary>How much more does calibration gain from the extra text?</summary>
<p>Compare the effect of each control on the calibrated and original algorithms.
A positive change favors calibration. This follow-up used the same 240 sources after
the means were known.</p>{report}
<p>Only the swapped-opening change clears zero under the scaled band. Both unscaled bands include zero.
The clearest result is a lower overall loss.</p></details>
<details><summary>What changes at prediction time?</summary><p>Each lookup tries a four-token match,
then shorter matches on a miss. Two sets of four weights control how much copying to trust.
The active weights update only after the next token is accepted. The calibrated overlay
keeps no source credit across predictions. The index still stores positions.</p>
<p>Direct votes included the correct ID for {support:,} of 61,440 tokens.
Compared with the older algorithm, those targets contributed +0.09340 nats and the others
−0.05781, both divided by all targets. The split requires knowing the answer and serves only
to explain the result.</p></details></section>
<section><h2 class="open">Beyond 262K, a few pairs drive the mean</h2>
<p>40 constructed 524K histories reused archived scores. The nearest changed
posting was at least {far['minimum_lag']:,} positions away. The neural input stayed fixed.</p>
{effects(z,6,8)}
<p>Removing the three largest positive differences separately for each comparison reverses both
averages. These controls leave a reliable advantage unresolved.</p>
<details><summary>A separate test on unused training-record endings</summary>
<p>This earlier experiment kept a separate distant index. It used 19 math pairs and
one Chinese pair. All three prespecified intervals included zero. Its records, predictor
and controls differ from the constructed panel.</p>{effects(z,8,10)}</details></section>
<section><h2>Qwen3.5-4B still leads</h2>
<p>16 shared 4K texts. Scores are bits per UTF-8 target byte averaged across domains.
Lower is better. This scale differs from the nats above.</p>{base}
<p class="note">Calibration reduced loss for all four LaLand readers under joint 95% bands.
The change for Qwen is uncertain. These texts are familiar development sources.</p></section>
<section><h2>Scope</h2>
<p>Each study used 10,000 bootstrap draws. The bands apply within each study.
All results concern next-token prediction. Copying a repeated ID does not establish
reasoning over distant text, free-generation quality or deployment speed.</p>
<details><summary>Verified aggregate SHA-256 values</summary>{foot}</details></section>
</main></body></html>
"""


if __name__=="__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("format",choices=("html","svg","csv"))
    print(dict(html=page,svg=figure,csv=csv_text)[p.parse_args().format](evidence()),end="")
