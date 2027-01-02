"""One matched F2 panel with a separately labeled generated CPU experiment."""
from argparse import ArgumentParser
from csv import writer
from html import escape
from io import StringIO
from math import exp, fsum

from adaptive_latency import verify as clock_check
from ordinary_backoff import CONTRASTS, SOURCES, TOL, check, read
from repeat_contribution import parent
from repeat_contribution.table import verify as vote_check
from .__main__ import FOLDER, REGIONS, ROOT

VOTES = "ac924d1ba670b690631fb1a369d8611eafd5c552d65f203599e98c57c4eabe12"
CLOCK = "f744071ad5401d2e649755c73ea99f0878953b743eee28f51e5338c3482977cc"
ORDER = {
    "native16":"Native 16K",
    "native4":"Native 4K",
    "keyed4":"4K index, four-token keys",
    "adaptive4":"Adaptive 4K index",
    "exchange":"16K index, exchanged opening",
    "intact":"Adaptive 16K index",
}
LABELS = dict(short_keys="Add short keys at 4K", more_history="Extend the index to 16K",
              opening="Use the correct opening", neural="Replace native 16K")


def inputs():
    old = parent()
    votes = vote_check(read(FOLDER/"repeat_contribution/result.json",VOTES))
    clock = clock_check(read(FOLDER/"adaptive_latency/result.json",CLOCK))
    identity = clock["identity"]
    check(old["terms"]==votes["terms"] and all(old[k]==identity[k] for k in
          ("step","seed","positions","checkpoint")) and identity["threads"]==1
          and identity["requests"]==48 and old["documents"]==240 and old["targets"]==61440
          and old["decision"]==dict(short_keys=True, extra_history=False,
                                     below_native16=True,all_pass=False),"changed evidence")
    return old,votes,clock


def region(old, votes, key):
    check(key in REGIONS, "unknown domain")
    def number(item):
        return item["mean"] if key=="mean" else item["by_domain"][key]
    levels = {k:number(old["levels"][k]) for k in ORDER}
    gains = {k:number(old["estimates"][k]) for k in LABELS}
    for k,(a,b) in CONTRASTS.items():
        check(abs(levels[a]-levels[b]-gains[k])<TOL, "unaligned views")
    panel = votes["pooled"] if key=="mean" else votes["by_domain"][key]
    z = panel["effects"]["sparse16"]
    missed = z["length"]["unsupported"]
    total = z["total"]
    check(total["n"]==(61440 if key=="mean" else 15360)
          and abs(levels["native4"]-levels["intact"]-total["gain"])<TOL,"wrong denominator")
    direct = fsum(v["gain"] for name,v in z["length"].items() if name!="unsupported")
    check(abs(direct+missed["gain"]-total["gain"])<TOL, "vote decomposition")
    parts = [("With a direct vote",total["n"]-missed["n"],direct),
             ("Without a vote",missed["n"],missed["gain"]),
             ("All targets",total["n"],total["gain"])]
    return levels,gains,parts


def csv(old,votes,clock):
    buf = StringIO()
    w = writer(buf,lineterminator="\n")
    w.writerow(["experiment","domain","measure","units","count","value","low95","high95","interval"])
    for k,title in REGIONS.items():
        levels,gains,parts = region(old,votes,k)
        n = parts[-1][1]
        for key,value in levels.items():
            w.writerow(["ordinary",title,ORDER[key],"nats per target",n,value,"","",""])
        for name,x in gains.items():
            band = old["estimates"][name]["band95"] if k=="mean" else ("","")
            w.writerow(["contrast",title,LABELS[name],"nats per target",n,x,*band,
                        "joint, paired" if k=="mean" else ""])
        for label,count,x in parts:
            w.writerow(["vote contribution",title,label,"nats per all targets in domain",count,
                        x,"","",""])
    for k in ("cpu","wall"):
        x = clock["report"][k]["ratios"]["N16/A16"]["total"]
        w.writerow(["generated",k,"Native16/adaptive16","time ratio",12,x["median"],
                    *x.get("ci95",("","")),"paired" if "ci95" in x else "descriptive"])
    return buf.getvalue()


def bars(old,votes,key):
    levels,gains,parts = region(old,votes,key)
    out = [f'<section class="pane" id="pane-{key}"><h3>{REGIONS[key]} · '
           f'{parts[-1][1]:,} targets</h3><div class="levels">']
    for name,value in levels.items():
        check(0<=value<5.2, "plot scale")
        out.append(f'<div class="row"><span>{ORDER[name]}</span><b>{value:.4f}</b>'
                   f'<span class="track"><i class="{name}" style="width:{100*value/5.2:.5f}%"></i>'
                   f'</span><span class="ppl">{exp(value):.2f} PPL</span></div>')
    out.append('</div><p>Bars start at zero. Lower loss is better. Perplexity is exp(mean loss).</p>'
               '<h3>Which targets contribute?</h3>'
               '<p>Native 4K minus adaptive 16K, with the same neural predictions. '
               'Each term uses the full target count above.</p>'
               '<table><thead><tr><th>Observed token</th><th>Targets</th><th>Contribution</th>'
               '</tr></thead><tbody>')
    for name,count,value in parts:
        out.append(f'<tr><td>{name}</td><td>{count:,}</td><td>{value:+.5f}</td></tr>')
    out.append('</tbody></table><p>The answer determines vote status. This split is descriptive '
               'and cannot select a prediction.</p></section>')
    return "".join(out)


def intervals(old):
    def x(v):
        check(-.06<v<.48, "interval out of range")
        return 100*(v+.06)/.54
    out = []
    for key,label in LABELS.items():
        t = old["estimates"][key]
        lo,hi = t["band95"]
        cls = "clear" if lo>0 else "open"
        out.append(f'<div class="ci {cls}"><span>{label}</span>'
                   f'<div class="forest" aria-hidden="true"><i style="left:{x(lo):.7f}%;'
                   f'width:{x(hi)-x(lo):.7f}%"></i><b style="left:{x(t["mean"]):.7f}%"></b>'
                   f'</div><span>{t["mean"]:+.5f} [{lo:+.5f}, {hi:+.5f}]</span></div>')
    return "".join(out)

CSS="""body{margin:0;background:#f5f5ee;color:#102e33;font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:960px;margin:auto;padding:3rem 1.2rem 5rem}p{max-width:74ch;margin:.6rem 0;color:#36515a}
h1,h2,h3{line-height:1.2;margin:1.4rem 0 .65rem}h1{font:600 clamp(2.2rem,5.4vw,4.4rem)/1.06 Georgia,serif;letter-spacing:-.035em;max-width:22ch}
h2{font-size:1.45rem}h3{font-size:1rem}
code,header small{font:600 .85rem ui-monospace,monospace;text-transform:uppercase;letter-spacing:.06em;color:#096a62}
header{margin-bottom:2rem;border-top:5px solid #133c43;padding-top:1.1rem}
article{border-top:1px solid #b6c9bf;padding:1rem 0 1.3rem}a{color:#005b66;text-underline-offset:.17em}
.pane,.paired{background:white;border-radius:12px;border:1px solid #d5dfd8;padding:1rem 1.3rem;margin-top:.8rem}.pane h3:first-child{margin-top:.3rem}
label{display:inline-block;cursor:pointer;font-weight:600;padding:.4rem .9rem;border-radius:5px;margin:.15rem 0}
input{position:absolute;opacity:0}input:checked+label{background:#135853;color:white}input:focus-visible+label{outline:3px solid #b0640c}
.pane{display:none}.track,.forest{background:#ecf0ed;position:relative;display:block;height:11px}
.row,.ci{display:grid;align-items:center;gap:.8rem;margin:.7rem 0;grid-template-columns:minmax(170px,16rem) 4rem 1fr 6rem;font-size:.92rem}
.row b,.ppl{text-align:right}.track i,.forest i{display:block;height:100%;background:#567780}.track .intact{background:#047367}
.track .exchange{background:#b67725}.ppl,.pane p,.paired p,footer{font-size:.89rem;color:#48616a}
table{width:100%;border-collapse:collapse;font-size:.94rem}td,th{text-align:right;padding:.47rem;border-bottom:1px solid #dce4df}td:first-child,th:first-child{text-align:left}
tr:last-child td{font-weight:bold}.ci{grid-template-columns:minmax(140px,13.3rem) 1fr minmax(200px,16rem);margin:1.1rem 0}
.ci span:last-child{text-align:right}.forest{height:5px}.forest:before{content:"";position:absolute;left:11.111111%;top:-12px;height:29px;border-left:1px dashed #475f66}
.forest i,.forest b{position:absolute;background:#007569}.forest b{height:12px;width:12px;top:-4px;border-radius:50%;transform:translateX(-6px)}
.open .forest i,.open .forest b{background:#b46b14}.clear span:last-child{font-weight:650}
footer{margin-top:2.5rem}
@media(max-width:710px){main{padding:1.4rem .9rem}.pane,.paired{padding:1rem}
.row{grid-template-columns:1fr 4rem 5.5rem;gap:.2rem;font-size:.88rem;margin:1rem 0}.track{grid-column:1/-1;grid-row:2;height:7px}
.ci{grid-template-columns:1fr;gap:.6rem;margin-bottom:1.7rem}.ci span:last-child{text-align:left}.forest:before{height:20px;top:-7px}td,th{padding:.4rem .2rem}}
@media print{.pane{display:block;break-inside:avoid}label,input{display:none}body{background:white}}"""


def html(old,votes,clock):
    levels,_,_ = region(old,votes,"mean")
    gain = 100*(levels["native16"]-levels["intact"])/levels["native16"]
    css, buttons, panes = [],[],[]
    for k,name in REGIONS.items():
        css.append(f"#pick-{k}:checked ~ #pane-{k}{{display:block}}")
        chosen = ' checked' if k=="mean" else ""
        buttons.append(f'<input id="pick-{k}" name="view" type="radio"{chosen} aria-controls="pane-{k}">'
                       f'<label for="pick-{k}">{escape(name)}</label>')
        panes.append(bars(old,votes,k))
    rate = clock["report"]["cpu"]["ratios"]["N16/A16"]["total"]
    t = clock["report"]["cpu"]["timings"]
    links = " · ".join(f'<a href="{ROOT}{k}/TABLES.md">{name}</a>' for k,name in
                       (("ordinary_backoff","Paired losses"),("repeat_contribution","Vote accounting"),
                        ("adaptive_latency","CPU timings")))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LaLand V2 · What does sparse context buy?</title><style>{CSS}{"".join(css)}</style></head>
<body><main><header><small>LaLand V2 &nbsp; / &nbsp; F2 · Step 11,778 · Seed 42</small>
<h1>Where does the sparse reader gain accuracy?</h1>
<p>A short neural window with a 16K index reduced loss <strong>{gain:.2f}%</strong>
relative to native 16K. The clearest gain came from using shorter lookup keys.
Whether the extra history helps remains uncertain.</p></header>
<article><h2>Compare the same targets</h2>
<p>240 development documents, 60 per domain. The adaptive lookup uses keys of one to three
tokens when a four-token key misses. Each sparse path keeps F2's native copy mechanism and
3,840 neural prefix tokens. Native 16K reads 16,128 prefix tokens. Values are nats per target.</p>
{"".join(buttons)}{"".join(panes)}</article>
<article><h2>Which differences are clear?</h2>
<p>All domains combined. Positive values favor the change. Bars show simultaneous
95% intervals across four comparisons, using 10,000 resamples of 120 document pairs.
Amber intervals cross the dashed zero line.</p>
<div class="paired">{intervals(old)}
<p>The middle rows compare the 16K index with a 4K index and with the opening
from another document. The last row changes both neural input length and readout.</p></div></article>
<article><h2>Separate timing check</h2>
<p>One CPU thread, three generated prompts, four paired blocks per prompt.
The median paired native-to-adaptive time ratio was <strong>{rate['median']:.3f}×</strong>
(95% interval {rate['ci95'][0]:.3f}–{rate['ci95'][1]:.3f}). Median native 16K CPU
time was {t['N16']['total']/1e9:.3f} s, versus {t['A16']['total']/1e9:.3f} s with the
16K index. The ratio uses paired times, so it can differ from the ratio of those medians.</p>
<p>Both paths include prefill and greedy decisions followed by eight supplied tokens.
These timings leave GPU serving cost and natural generation speed open.</p></article>
<footer>One 200.7M model trained for 10B positions. This comparison uses development text.
It cannot establish a learned 262K context benefit.<p>{links}</p></footer>
</main></body></html>
"""


if __name__=="__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("output",choices=("html","csv"))
    option = p.parse_args().output
    print((html if option=="html" else csv)(*inputs()),end="")
