"""Offline figure for the fixed 10B F2 development history interventions."""
from html import escape
from math import isfinite
from pathlib import Path

from .analysis import PIN, evidence, verify
from remote_endpoint.table import read

HERE = Path(__file__).resolve().parent
SENSITIVITY = "920e36260d9c51f3fe24cf96e6ff29dc76b78ee960f4670dc07bee2356f5a7d3"
CACHE = "480779cba07bfcf9568206855077a24ead999e1c0180ebe42eefb02f90092cd5"
PRIMARY = (
    ("live_length", "Add the opening", "Loss with 262K minus loss with the original 524K."),
    ("live_identity", "Restore its identity", "Exchanged minus original, both at 524K."),
    ("off_length", "Add it, pointer off", "Compare the same two lengths without direct copying."),
    ("off_identity", "Restore it, pointer off", "Keep the 524K length and disable direct copying."),
    ("linear", "Linear memory alone", "Exchange at fixed addresses, pointer off. Subtract the disabled exchange effect."),
)
QUERY = (
    ("live_feedback_short", "Query two at 262K", "One query minus two at the same weights."),
    ("live_feedback_full", "Query two at 524K", "One query minus two with all 524K positions."),
    ("live_feedback_length", "Extra length benefit", "Change from adding a second query to the length comparison."),
    ("live_feedback_identity", "Extra sensitivity to identity", "Change from adding a second query to the exchange comparison."),
)
EXTERNAL = (
    ("over_base", "Neural reader alone", "Add the external predictor to exactly the same neural probabilities."),
    ("over_buffer", "Recent index", "The alternative retains only the last 266,240 positions."),
    ("swap", "Exchanged index", "The alternative gets a different opening of the same length."),
    ("over_full", "Full index alone", "The alternative always uses the full index."),
    ("over_static", "Equal blend", "The alternative averages the two length predictors at every token."),
)


def inputs():
    d = evidence(PIN)
    inf = verify(read(HERE / "summary.json", SENSITIVITY), d)
    sparse = read(HERE.parent / "remote_length/trained-11778.json", CACHE)
    if (sparse["evidence"] != PIN or sparse["receipt"] != inf["receipt"]
            or sparse["geometry"] != d["binding"]["schedule"]
            or sparse["metrics"]["criteria"] != {"adaptive": False, "useful": False}
            or d["results"]["native_both_positive"]):
        raise ValueError("changed decision or observations")
    return d["results"]["effects"]["all"], inf, sparse["metrics"]["scores"]


def _number(v):
    return f"{v:+.6f}".replace("-", "−")


def _panel(tag, title, caption, domain, terms, effects, sensitivity):
    def pos(x):
        a, b = domain
        if not isfinite(x) or not a <= x <= b:
            raise ValueError("point outside chart")
        return 100 * (x-a) / (b-a)

    zero = pos(0)
    out = [f'<section id="p{tag}" style="--zero:{zero:.4f}%"><h2>{escape(title)}</h2>',
           f'<p>{escape(caption)}</p><div class="heading"><b>Comparison</b>'
           f'<div class="axis"><span>{_number(domain[0])}</span>'
           f'<span>0</span><span>{_number(domain[1])}</span></div>'
           '<b>Mean and 95% interval</b></div>']
    for key, name, note in terms:
        effect = effects[key]
        lo, hi = effect["ci95"]
        mean, lang = effect["mean"], effect["by_domain"]
        if not lo <= mean <= hi:
            raise ValueError("unexpected ordering")
        side = "clears" if lo > 0 else "below" if hi < 0 else "spans"
        details = [escape(note), f'English {_number(lang["en"])}. Chinese {_number(lang["zh"])}.']
        if key in sensitivity:
            v = sensitivity[key]
            a, b = v["drop_one_range"]
            details.append(f'{v["positive"]}/20 pairs positive. Median {_number(v["median"])}. '
                           f'Single-deletion range [{_number(a)}, {_number(b)}].')
        out.append(
            f'<details class="{side}"><summary><b>{escape(name)}</b>'
            f'<span class="bar" aria-hidden="true"><i style="left:{pos(lo):.4f}%;'
            f'width:{pos(hi)-pos(lo):.4f}%"></i><em style="left:{pos(mean):.4f}%"></em></span>'
            f'<span class="num">{_number(mean)} <small>[{_number(lo)}, {_number(hi)}]</small></span>'
            '</summary><p>' + " ".join(details) + '</p></details>'
        )
    return "".join(out) + "</section>"


def render():
    neural, influence, sparse = inputs()
    panels = [
        ("Neural history", "Did the opening improve prediction?",
         "Positive values favor the original, longer view. Both first rows had to clear zero. "
         "Eight of 20 pairs favored both. Removing a single pair reversed both means.",
         (-.05, .05), PRIMARY, neural),
        ("Second query", "What changed with a second query?",
         "Positive values favor two queries for the stated contrast. Query two increased sensitivity "
         "to which opening was present on 16 of 20 pairs. Its extra length benefit is uncertain.",
         (-.0014, .0014), QUERY, neural),
    ]
    for label, name in (("neural262", "262K"), ("neural524", "524K")):
        panels.append((
            f"Index + {name}", f"Add an index to the {name} neural scores",
            "Positive values favor the dynamic predictor over the named alternative. "
            "The 262K base determines the decision. Benefits over both the recent and exchanged "
            "index had to clear zero. The exchange interval includes zero.",
            (-.15, .51), EXTERNAL, sparse[label]["all"],
        ))
    nav, charts = [], []
    for i, (short, title, caption, bounds, terms, effects) in enumerate(panels):
        nav.append(f'<input type="radio" id="t{i}" name="tab"'
                   + (" checked" if not i else "") + f'><label for="t{i}">{short}</label>')
        charts.append(_panel(i, title, caption, bounds, terms, effects, influence["effects"]))
    return HEAD + "".join(nav + charts) + FOOT


HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>LaLand-V2 · Which history helps F2?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f1;color:#172f33;font:16px/1.48 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:clamp(16px,4vw,48px)}
h1,h2{line-height:1.15;letter-spacing:-.03em;margin:0 0 14px}
h1{font-size:clamp(30px,4.3vw,54px);font-family:Georgia,serif;font-weight:500}
h2{font-size:24px}header>strong{font:700 12px/3 system-ui;letter-spacing:.16em;color:#006550}
p{max-width:77ch;margin:0 0 18px;color:#3b5055}
header{padding-bottom:6px}header div{display:flex;gap:3px;margin:20px 0}
header div span{padding:10px 12px;font-size:13px;background:#cce7de;flex:1;color:#0a594b}
header div span+span{background:#dae4ed;color:#1c4665}
input{position:absolute;opacity:0;width:1px;height:1px}
label{display:inline-block;cursor:pointer;color:#235056;padding:9px 14px;margin:0 3px 6px 0;
border:1px solid #abc2bf;border-radius:20px;font-size:14px;font-weight:650}
input:focus-visible+label,summary:focus-visible{outline:3px solid #ac5716;outline-offset:2px}
input:checked+label{background:#174447;color:white;border-color:#174447}
section{display:none;background:white;border-radius:15px;margin:12px 0 16px;padding:clamp(13px,2.6vw,30px)}
#t0:checked~#p0,#t1:checked~#p1,#t2:checked~#p2,#t3:checked~#p3{display:block}
.heading,summary{display:grid;grid-template-columns:25% 1fr 29%;gap:12px;align-items:center}
.heading{font-size:12px;color:#4a6469;margin:26px 0 7px}
.axis{display:flex;justify-content:space-between;position:relative;font-variant-numeric:tabular-nums}
.axis span:nth-child(2){position:absolute;left:var(--zero);transform:translateX(-50%)}
details{border-top:1px solid #dde7e6;--tone:#517190}details.clears{--tone:#007754}
summary{cursor:pointer;list-style:none;font-size:14px;padding:15px 0}
summary::-webkit-details-marker{display:none}summary b:before{content:"+ ";color:#32625e}
details[open] summary b:before{content:"− "}details p{font-size:14px;margin:0 0 18px}
.bar{display:block;height:38px;background:#f1f5f6;position:relative;border-radius:4px}
.bar:before,.bar i,.bar em{display:block;position:absolute}
.bar:before{content:"";left:var(--zero);width:1px;background:#7d8f94;top:0;bottom:0}
.bar i{top:17px;height:4px;border-radius:3px;background:var(--tone)}
.bar em{width:13px;height:13px;top:12px;border-radius:50%;background:var(--tone);
border:2px solid white;transform:translateX(-50%);box-shadow:0 0 0 1px var(--tone)}
.num{font:600 14px/1.6 ui-monospace,monospace;color:var(--tone)}
small{display:block;color:#344d53;font-size:12px;white-space:nowrap;font-weight:400}
footer p{font-size:14px;margin:8px 0}
@media(max-width:810px){.heading,summary{grid-template-columns:1fr auto}.heading b{display:none}
.axis,.bar{grid-column:1/-1}.num{grid-column:2;grid-row:1;font-size:13px}summary{gap:5px}small{font-size:11px}}
@media(max-width:440px){.num{grid-column:1/-1;grid-row:2}summary{grid-template-columns:1fr}}
@media print{input,label{display:none}section{display:block;break-inside:avoid}body{background:white}}
</style></head><body><main>
<header><strong>LALAND-V2 &nbsp; / &nbsp; 10B TRAINING POSITIONS</strong>
<h1>Does F2 use the distant opening?</h1>
<p>The first 258,048 positions can be exchanged without changing the final 266,240.
The same model predicts 256 tokens in each of 40 English and Chinese histories.</p>
<div><span>Opening<br><b>258,048 positions</b></span>
<span>Retained<br><b>266,240 positions</b></span></div></header>
"""
FOOT = """<footer>
<p><b>Read each comparison in nats saved per target.</b> Open a row for language means and available sensitivity checks.
The dot marks the mean. The line marks the pointwise 95% interval. Green indicates a positive lower bound.
The horizontal scale changes across tabs.</p>
<p>10,000 paired resamples preserve the ten reciprocal pairs in each language. One training seed.
No target had a 262K prefix inside its own source record. Evidence on packed histories
cannot establish generalization to continuous long documents.</p>
</footer></main></body></html>"""


if __name__ == "__main__":
    print(render())
