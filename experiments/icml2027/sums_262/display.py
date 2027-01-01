"""Render a standalone development comparison with no code executed in the browser."""

from html import escape
from answer_assignment.additive_report import REF, sources
from digit_loss.report import ARMS, LABELS, need
from sums_262.table import HERE, read


STYLES = """
*{box-sizing:border-box}html{color-scheme:light}body{font:16px/1.48 system-ui,Arial,sans-serif;color:#102f37;background:#f4f6f5;margin:0}
main{max-width:980px;margin:auto;padding:30px clamp(14px,4vw,36px)}
h1,h2,h3,p{margin:.35em 0}h1{font-size:clamp(1.72rem,4vw,2.55rem);line-height:1.12;letter-spacing:-.045em}
h2{font-size:1.1rem;letter-spacing:-.01em}h3{font-size:1rem}header p{max-width:74ch}
small,.muted,footer{font-size:.87rem;color:#485e65}.legend{font-weight:700;margin-bottom:1rem}
.tag{text-transform:uppercase;letter-spacing:.095em;font-weight:700;font-size:.72rem;color:#386068}
input{position:absolute;opacity:0;width:1px;height:1px}
label{display:inline-block;cursor:pointer;padding:8px 12px;border-radius:7px;background:white;border:1px solid #becbce;color:#304d54;font-size:.84rem;margin:3px 2px 3px 0}
input:focus-visible+label{outline:3px solid #7763c0;outline-offset:2px}
input:checked+label{background:#123c47;color:white;border-color:#123c47;font-weight:700}
article{display:none}section{padding:18px;border:1px solid #dce4e4;border-radius:12px;margin-top:14px;background:white}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.grid section{margin-top:9px}
.f1{--c:#087269}.f2{--c:#914000}.f1 h3,.f2 h3{color:var(--c)}
.metric{display:flex;align-items:baseline;justify-content:space-between;gap:8px;font-size:.91rem;margin-top:11px}
.meter{height:9px;overflow:hidden;border-radius:2px;background:#e6eceb}.ink{background:var(--c);height:100%}
b,td{font-variant-numeric:tabular-nums}.metric b{white-space:nowrap}
table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{padding:7px 5px;text-align:right;border-bottom:1px solid #dde6e4}
th:first-child{text-align:left;font-weight:500}thead th{font-size:.81rem;font-weight:700}
.lead{font-size:1.01rem;font-weight:600;margin:.8em 0 .25em}
footer{margin:14px 1px;overflow-wrap:anywhere}code{font-size:.78rem}
@media(max-width:610px){.grid{grid-template-columns:1fr;gap:0}section{padding:13px}th,td{font-size:.82rem;padding:6px 2px}label{padding:9px}main{padding-top:16px}}
@media print{body{background:white}input,label{display:none}article{break-inside:avoid}footer{break-inside:avoid}}
"""


def bars(arm, s, err):
    need(s["prompts"] == 160 and s["families"] == 40)
    need(all(err[k] == s[k] for k in ("first", "exact", "prompts")))
    n = 160
    out = []
    for i in (1, 2, 3):
        n -= err[f"wrong_{i}"]
        out.append(n)
    need(out[0] == s["first"] and out[-1] == s["exact"])
    vals = [s["both_pages"], *out]
    labels = [
        "Both operand pages found",
        "First digit correct",
        "First two digits correct",
        "All three correct",
    ]
    name = {"F1": "One query", "F2": "Two queries"}[arm]
    yield f'<section class="{arm.lower()}"><h3>{arm} · {name}</h3>'
    for text, v in zip(labels, vals, strict=True):
        need(type(v) is int and 0 <= v <= 160)
        yield f'<div class="metric">{text}<b>{v} / 160</b></div>'
        yield f'<div class="meter" aria-hidden="true"><div class="ink" style="width:{100*v/160:g}%"></div></div>'
    yield f'<p class="metric">First digit NLL<b>{s["first_nll"]:.5f} nats</b></p></section>'


def panel(mode, assign, errors, raw):
    ss = [raw[a]["results"]["all"][mode] for a in ARMS]
    yield f'<article id="p-{mode}"><h2 class="lead">{escape(LABELS[mode])} · unaided generation</h2>'
    yield '<div class="grid">'
    for a, s in zip(ARMS, ss, strict=True):
        yield from bars(a, s, errors["readers"][a]["by_language"]["all"][mode])
    yield "</div><section><h2>What changes when the scorer knows the four leading digits?</h2>"
    yield '<p class="muted">Each background has four prompts with different correct leading digits. Matching requires the offline scorer to use each digit exactly once. It can succeed even when all four generated sums are wrong.</p>'
    yield '<table><thead><tr><th scope="col">Share of 40 families</th><th scope="col">F1</th><th scope="col">F2</th></tr></thead><tbody>'
    credit = [assign["readers"][a]["all"][mode]["assignment_credit"] for a in ARMS]
    for question, values in (
        ("Four exact sums without help", [s["joint"] / 40 for s in ss]),
        ("Four separate correct choices¹", [s["joint_choice"] / 40 for s in ss]),
        ("One-to-one matching credit²", credit),
    ):
        need(all(0 <= x <= 1 for x in values))
        yield f'<tr><th scope="row">{question}</th><td>{values[0]:.2%}</td><td>{values[1]:.2%}</td></tr>'
    yield '</tbody></table><p class="muted">¹ Each leading digit must be the unique top choice among four. ² Credit splits ties among 24 assignments. Chance under uniform random assignment is 4.17%.</p></section></article>'


def render():
    assign, errors = sources()
    raw = {
        a: read(
            HERE / "evidence" / f"{a}-11650.json", errors["readers"][a]["aggregate"]
        )
        for a in ARMS
    }
    yield '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    yield "<title>Two distant operands · LaLand-V2 development</title><style>" + STYLES
    for key in LABELS:
        yield f"#r-{key}:checked~#p-{key}{{display:block}}"
    yield '</style></head><body><main><header><p class="tag">LaLand-V2 · 262,144 positions · update 11,650</p>'
    yield "<h1>Finding both numbers is only the first step</h1>"
    yield "<p>With memory intact, both readers retrieved both operands every time. F1 generated eight correct sums from two backgrounds. F2 generated none. Use the controls to see which errors change when a memory path is disabled.</p></header>"
    yield '<h2 class="lead">Choose an inference condition</h2>'
    for mode, title in LABELS.items():
        checked = " checked" if mode == "live" else ""
        yield f'<input id="r-{mode}" name="condition" type="radio"{checked}><label for="r-{mode}">{escape(title)}</label>'
    for mode in LABELS:
        yield from panel(mode, assign, errors, raw)
    yield "<footer><p>Evidence gaps of 137,920 to 255,552 positions. These prompts test shorter distances than 262,144. Twenty English and twenty Chinese families share one training seed, 42. Only the leading digits of the operands vary within a family. The first error counts and known-set matching are exploratory.</p>"
    yield "<p>The sparse-off control also removes the pointer and returns those pages to linear memory. The memory-off control retains the encoded prefix. Bars use all 160 prompts. First digit NLL uses the entire vocabulary. Lower is better.</p>"
    yield f"<details><summary>Reproduction</summary><p>Run <code>python -BS -m sums_262.display</code> from experiments/icml2027. The assignment record links both raw summaries and the first-error analysis.</p><code>SHA-256 {REF}</code></details></footer></main></body></html>"


if __name__ == "__main__":
    print("\n".join(render()))
