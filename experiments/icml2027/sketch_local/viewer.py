"""Check prior reader identities and build a local comparison of the 12 forecasts."""

from hashlib import sha256
from html import escape
import json
from pathlib import Path

from sketch_compose_report import render, validate


HERE = Path(__file__).resolve().parent
DIGEST = "29f934e0d63a0426fc5e08d7ef9fa24a12e3ac7c33624649e732ec8be5646ea6"
NAMES = {
    "LL": "Lexical only", "LS": "One search", "LF": "Two searches", "LR": "Feedback",
    "GL": "Lexical only", "GS": "One search", "GF": "Two searches", "GR": "Feedback",
    "C": "Calibrated copy", "X": "Contextual, local keys", "B": "Bounded, 16K neural",
    "T": "Full contextual",
}
DOMAINS = ("All", "English", "Chinese", "math", "QA")


def require(value):
    if not value:
        raise ValueError("comparison records do not agree")


def read(name, pin):
    data = (HERE.parent / name).read_bytes()
    require(sha256(data).hexdigest() == pin)
    return json.loads(data)


def audit(data):
    b = data["binding"]
    prior = read("sketch_trial/result.json", b["primary"])
    other = read("crossed_history/result.json", b["cross"])
    require(b["baseline"] == prior["binding"] and b["records"] == prior["records"])
    require(other["source"] == prior["binding"]["model"] and b["fit"] == prior["binding"]["fit"])
    require(other["panel_digest"] == data["panel_digest"])
    require(other["linked_targets"] == data["linked_targets"] == prior["binding"]["targets"])
    summary = data["comparison"]
    validate(summary)
    check = data["independent"]
    require(check["effects"] == 14 and check["constant"] == 0 and check["maximum"] < 1.e-12)
    require(abs(check["critical"] - summary["critical"]) < 1.e-12)
    paths = {x["path"]: x for x in summary["losses"]}
    reference = {x["path"]: x for x in other["outcomes"]["mid"]["losses"]}
    for key, orig in (("C", "C4_16"), ("X", "RL"), ("T", "R16")):
        require(paths[key] == dict(reference[orig], path=key))
    for name, group in prior["primary"]["readers"]["R"]["domains"].items():
        require(paths["B"]["by_domain"][name] == group["hits"])
        require(abs(paths["B"]["domains"][name] - group["nll"]) < 1.e-12)
    controls, work = data["controls"], data["work"]
    require(controls["changes"] == [0, 15, 16, 31, 32, 123, 255, -1])
    require(controls["maximum"] == controls["local"] == 0.)
    require(work["targets"] == 16384 and work["projections"] == 64 * 4096)
    for key in ("GS", "GF", "GR"):
        row, detail = work["paths"][key], work["composition"][key]
        require(row["entries"] == detail["listed"] and row["max_width"] == detail["max_listed"] <= 143)
        require(row["repairs"] == detail["adjusted_rows"] == 0)
    require((render(summary).rstrip() + "\n").encode() == (HERE / "TABLES.md").read_bytes())
    return paths


CSS = """
*{box-sizing:border-box}body{background:#f5f4ef;color:#162733;font:16px/1.48 system-ui,sans-serif;margin:0}
main{max-width:960px;margin:2rem auto;padding:0 20px}h1,h2{line-height:1.15;letter-spacing:-.02em}
h1{font-size:clamp(27px,4vw,41px);max-width:21em;margin:.35em 0}h2{font-size:20px;margin:.25em 0}
p{max-width:76ch}small,.caption{color:#46606a}.kicker{font-weight:750;letter-spacing:.09em;font-size:13px;color:#006659}
nav{display:flex;flex-wrap:wrap;gap:.5em;margin:1.2rem 0}input{position:absolute;opacity:0}
label{background:white;border:1px solid #acb9b8;padding:.4em .8em;border-radius:5px;cursor:pointer}
label:hover{border-color:#006659}section{display:none;padding:18px 18px 8px;background:white;border:1px solid #d4dcd9}
.bar{display:inline-block;background:#217f73;height:12px;vertical-align:middle;border-radius:0 2px 2px 0}
.comparator{background:#4b6594}table{border-spacing:0;font-variant-numeric:tabular-nums;width:100%;font-size:15px}
th,td{text-align:right;padding:6px;border-bottom:1px solid #e4e9e6}th:first-child,td:first-child{text-align:left}
th{font-size:13px;color:#43626a}td.chart{width:34%;text-align:left}td b{display:inline-block;width:27px;color:#406470}
th.group{padding-top:15px;color:#066d60;letter-spacing:.03em}footer{font-size:14px}code{word-break:break-all}
details{margin-top:16px}summary{font-weight:650;cursor:pointer}li{margin:7px 0}
@media(max-width:600px){main{padding:0 9px}section{padding:12px 7px}th,td{padding:5px 2px;font-size:12px}
td b{width:20px}.chart{display:none}label{font-size:13px;padding:.4em .6em}}
"""


def panel(paths, i):
    domain = DOMAINS[i]
    def value(k):
        row = paths[k]
        return ((row["mean"], row["correct"]) if i == 0
                else (row["domains"][domain], row["by_domain"][domain]))

    delta = value("LR")[0] - value("GR")[0]
    hits = value("GR")[1] - value("LR")[1]
    targets = 4096 if i else 16384
    out = [f'<section id="p{i}"><h2>{domain} · {targets:,} targets</h2>',
           f'<p>With feedback, extending lexical history saved <b>{delta:.5f}</b> nats '
           f'and changed correct predictions by <b>{hits:+,}</b>. Neural input stayed at 4K.</p>',
           '<table><thead><tr><th scope="col">Reader</th><th class="chart">Loss · 0 to 4 nats</th>'
           '<th>Loss ↓</th><th>Hits ↑</th><th>Accuracy</th></tr></thead>']
    for title, keys in (("4K neural · 4K lexical", ("LL", "LS", "LF", "LR")),
                        ("4K neural · 16K lexical", ("GL", "GS", "GF", "GR")),
                        ("References", ("C", "X", "B", "T"))):
        out.append(f'<tbody><tr><th class="group" colspan="5" scope="rowgroup">{title}</th></tr>')
        for k in keys:
            loss, correct = value(k)
            require(0 <= loss <= 4 and 0 <= correct <= targets)
            cls = "bar comparator" if k in ("C", "X", "B", "T") else "bar"
            out.append(f'<tr><td><b>{k}</b>{escape(NAMES[k])}</td><td class="chart">'
                       f'<span class="{cls}" style="width:{25*loss:.4f}%"></span></td>'
                       f'<td>{loss:.5f}</td><td>{correct:,}</td><td>{100*correct/targets:.2f}%</td></tr>')
        out.append("</tbody>")
    out.append('</table><p class="caption">C and X use 4K neural input with 16K lexical memory. '
               'B and T use the full 16K neural window. X uses the midpoint for missing write confidence.</p></section>')
    return "".join(out)


def page(data):
    paths = audit(data)
    style, choices, labels, pages = [CSS], [], [], []
    for i, name in enumerate(DOMAINS):
        extra = " checked" if i == 0 else ""
        style.append(f'#d{i}:checked~#p{i}{{display:block}}'
                     f'#d{i}:checked~nav label[for="d{i}"]{{background:#163d42;color:white}}'
                     f'#d{i}:focus-visible~nav label[for="d{i}"]{{outline:3px solid #d78024}}')
        choices.append(f'<input type="radio" name="domain" id="d{i}"{extra}>')
        labels.append(f'<label for="d{i}">{name}</label>')
        pages.append(panel(paths, i))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LaLand-V2 · Lexical and neural memory</title><style>{''.join(style)}</style>
<main><div class="kicker">LALAND-V2 &nbsp; / &nbsp; F2 · 11,778 &nbsp; / &nbsp; DEVELOPMENT</div>
<h1>How much history needs a neural pass?</h1>
<p>A 4K decoder with 16K lexical memory came within 0.01196 nats of the full-window
bounded reader. The full contextual reference still led by 0.32930. Choose a domain to compare paths.</p>
{''.join(choices)}<nav aria-label="Domain">{''.join(labels)}</nav>{''.join(pages)}
<details open><summary>What the pooled comparisons establish</summary>
<ul><li>Older lexical memory with feedback saved 0.07988 nats [0.01398, 0.14579].</li>
<li>Updating the second address saved 0.00184 [−0.00198, 0.00565]. The evidence is inconclusive.</li>
<li>Words last seen more than 4,096 positions back contributed 0.02413 [−0.00132, 0.04958]
to the gain from longer memory. Recent repeats supplied most of the gain.</li></ul></details>
<footer><p>Each of 64 familiar development histories contributed 256 next-token predictions, with 16 histories
per domain. Joint 95% bands cover 14 loss comparisons. Individual domains and hits are descriptive.
A shorter neural input does not establish a wall-time improvement.</p>
<p>Reproducible from the aggregate result<br><code>{DIGEST}</code></p></footer></main></html>
"""


if __name__ == "__main__":
    print(page(read("sketch_local/result.json", DIGEST)), end="")
