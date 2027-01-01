"""Render the verified cycle-four development endpoints offline."""

import csv
from io import StringIO
import math
from . import load

READERS = ("F1", "F2", "H1", "H2")
ORDER = (10882, 11394, 11650, 11778)


def endpoints():
    keys = [step for step in ORDER if step in load.PINS]
    if keys != list(ORDER[: len(keys)]) or len(keys) < 3 or set(keys) != set(load.PINS):
        raise ValueError("require all successive full-width endpoints")
    return [load.stage(step, load.PINS[step]) for step in keys]


def percentage(n):
    return f"{n:+.3f}%"


def score(x, digits=5):
    return "—" if x is None else f"{x:.{digits}f}"


def numeric(x):
    return x is None or type(x) in (float, int) and math.isfinite(x)


def readout(items):
    steps = [d["step"] for d in items]
    if steps != list(ORDER[: len(items)]) or len(steps) not in (3, 4):
        raise ValueError("incomplete sequence")
    for i, d in enumerate(items):
        if (
            d["width"] != 65536 << i
            or d["positions"] != 10_000_000_000 - (3 - i) * 2**30
            or set(d["readers"]) != set(READERS)
        ):
            raise ValueError("unexpected stage")
        for arm in READERS:
            p = d["readers"][arm]
            a, l, h = p["penalty"]
            numbers = [
                p[k] for k in ("nll16", "nllfull", "nll4", "optimizer_hours", "bpb")
            ]
            if (
                not all(numeric(z) and z is not None and z > 0 for z in numbers)
                or not all(numeric(z) and z is not None for z in (a, l, h))
                or not l <= a <= h
                or not math.isclose(
                    a, p["nllfull"] - p["nll4"], abs_tol=1e-8, rel_tol=0
                )
                or not all(
                    type(p[k]) is int and 0 <= p[k] <= 40
                    for k in ("exact", "removed", "revised", "stale")
                )
                or p["revised"] + p["stale"] > 40
            ):
                raise ValueError("inconsistent public scores")
        if not numeric(d["qwen_bpb"]) or d["qwen_bpb"] is None or d["qwen_bpb"] <= 0:
            raise ValueError("missing reference")
        if i == 0:
            if d["cost"] is not None and d["cost"] != {"F": None, "H": None}:
                raise ValueError("unsupported cost measurement")
        else:
            if not isinstance(d["cost"], dict) or set(d["cost"]) != {"F", "H"}:
                raise ValueError("missing matched cost")
            for ci in d["cost"].values():
                if ci is None:  # a genuine unbracketed comparison has no estimate
                    continue
                a, l, h = ci
                if (
                    not all(numeric(x) and x is not None for x in (a, l, h))
                    or not l <= a <= h
                ):
                    raise ValueError("invalid gain")
    return items


def table(items):
    f = StringIO()
    out = csv.writer(f, lineterminator="\n")
    out.writerow(
        (
            "step",
            "positions",
            "width",
            "reader",
            "ordinary_nll_16k",
            "packed_nll_4k",
            "packed_nll_full",
            "full_minus_4k",
            "paired_lo",
            "paired_hi",
            "original_correct_40",
            "removed_reproduced_40",
            "latest_correct_40",
            "stale_40",
            "shared_4k_bpb",
            "qwen35_4b_bpb",
            "retained_optimizer_h100h",
            "gain_pct_vs_one_at_matched_hours",
            "gain_pct_lo",
            "gain_pct_hi",
        )
    )
    for d in readout(items):
        for arm in READERS:
            p = d["readers"][arm]
            ci = d["cost"][arm[0]] if arm[1] == "2" and d["cost"] else None
            out.writerow(
                (
                    d["step"],
                    d["positions"],
                    d["width"],
                    arm,
                    p["nll16"],
                    p["nll4"],
                    p["nllfull"],
                    *p["penalty"],
                    p["exact"],
                    p["removed"],
                    p["revised"],
                    p["stale"],
                    p["bpb"],
                    d["qwen_bpb"],
                    p["optimizer_hours"],
                    *(ci if ci is not None else [None] * 3),
                )
            )
    return f.getvalue()


def strip(ci, axis, *, pct=False):
    number, low, high = ci
    bottom, top = axis
    if not bottom <= low <= number <= high <= top:
        raise ValueError("interval outside shared axis")
    pos = lambda x: 100 * (x - bottom) / (top - bottom)
    color = (
        "positive"
        if (low > 0 if pct else high < 0)
        else "negative" if (high < 0 if pct else low > 0) else "unclear"
    )
    mark = f'<i class="target" style="left:{pos(.5):.6f}%"></i>' if pct else ""
    return (
        f'<div aria-hidden="true" class="rail {color}">'
        f'<i class="zero" style="left:{pos(0):.6f}%"></i>{mark}'
        f'<b style="left:{pos(low):.6f}%;width:{pos(high)-pos(low):.6f}%"></b>'
        f'<span style="left:{pos(number):.6f}%"></span></div>'
    )


def scale(items, cost):
    cis = (
        [c for d in items for c in (d["cost"] or {}).values() if c is not None]
        if cost
        else [p["penalty"] for d in items for p in d["readers"].values()]
    )
    step = 0.5 if cost else 0.01
    low = min([t[1] for t in cis] + [0.0])
    high = max([t[2] for t in cis] + [0.5 if cost else 0.0])
    return (math.floor(low / step - 0.15) * step, math.ceil(high / step + 0.15) * step)


def unit(x, cost):
    return percentage(x) if cost else f"{x:+.4f}"


def interval(c):
    if c is None:
        return "—"
    return f"{c[0]:+.5f} [{c[1]:+.5f}, {c[2]:+.5f}]"


def clock(c):
    return (
        f"{percentage(c[0])} [{percentage(c[1])}, {percentage(c[2])}]"
        if c is not None
        else "—"
    )


def forest(entries, axis, *, cost):
    low, high = axis
    static = "Target +0.5%" if cost else "Zero = tie"
    rows = []
    for label, ci in entries:
        rows.append(
            f'<div class="effect"><strong>{label}</strong>{strip(ci,axis,pct=cost)}'
            f"<span>{clock(ci) if cost else interval(ci)}</span></div>"
        )
    return (
        f'<div class="forest">'
        + "".join(rows)
        + f'<div class="key"><i></i><div><span>{unit(low,cost)}</span><span>{static}</span>'
        f"<span>{unit(high,cost)}</span></div></div></div>"
    )


def panel(d, loss_axis, cost_axis):
    r = d["readers"]
    winner = min(READERS, key=lambda a: r[a]["nll16"])
    best = max(READERS, key=lambda a: r[a]["revised"])

    def leader(a, key):
        v = r[a][key]
        return " / ".join(t for t in READERS if r[t][key] == v)

    harmed = sum(p["penalty"][1] > 0 for p in r.values())
    rows = []
    for a in READERS:
        x = r[a]
        rows.append(
            f'<tr><th scope="row">{a}</th><td>{score(x["nll16"])}</td><td>{score(x["nll4"])}</td>'
            f'<td>{score(x["nllfull"])}</td><td>{x["exact"]}</td><td>{x["removed"]}</td>'
            f'<td>{x["revised"]}</td><td>{x["stale"]}</td><td>{x["optimizer_hours"]:.2f}</td></tr>'
        )
    contrast = forest([(a, r[a]["penalty"]) for a in READERS], loss_axis, cost=False)
    estimates = [
        (k + "2", v) for k in ("F", "H") if (v := (d["cost"] or {}).get(k)) is not None
    ]
    if estimates:
        work = forest(estimates, cost_axis, cost=True)
        for k, ci in d["cost"].items():
            if ci is None:
                work += f"<p>{k}2 has no matched estimate at this stage.</p>"
        if d["step"] == 11778:
            explanation = "F2 versus F1 here is the primary comparison. H2 versus H1 is secondary."
        else:
            explanation = "This is an interim comparison. The primary comparison is F2 versus F1 at 10B."
        work += f"<p>The dashed mark is the +0.5% target for F2. {explanation} Interpolation uses retained optimizer time. It excludes serving time.</p>"
    else:
        work = "<p>This stage has no matched estimate under the endpoint protocol. The individual optimizer clocks above give the recorded times.</p>"
    refs = [("Qwen3.5-4B", d["qwen_bpb"])] + [(a, r[a]["bpb"]) for a in READERS]
    limit = math.ceil(max(x[1] for x in refs) * 2) / 2
    bars = "".join(
        f'<div class="bar"><strong>{a}</strong><div><i style="width:{v/limit:.6%}"></i></div>'
        f"<span>{score(v)}</span></div>"
        for a, v in refs
    )
    return f"""<article id="p{d['step']}">
    <div class="meta">Step {d['step']:,} · {d['positions']:,} positions · {d['width']:,} maximum context</div>
    <div class="cards"><div><small>Lowest ordinary NLL</small><b>{leader(winner,'nll16')} &nbsp; {score(r[winner]["nll16"])}</b></div>
    <div><small>Most revised facts correct</small><b>{leader(best,'revised')} &nbsp; {r[best]['revised']} / 40</b></div>
    <div><small>Higher full loss, interval above zero</small><b>{harmed} / 4 readers</b></div></div>
    <section><h2>Four readers at the same exposure</h2>
    <p>Lower loss is better. For the four fact columns, the denominator is 40. Lower counts are better for removed answers reproduced and stale revisions.</p>
    <div class="scroll" tabindex="0" role="region" aria-label="All reader scores">
    <table><thead><tr><th scope="col">Reader</th><th>Ordinary<br>16K</th><th>Packed<br>4K</th><th>Packed<br>full</th><th>Original<br>correct</th><th>Removed<br>repeated</th><th>Latest<br>correct</th><th>Stale<br>answer</th><th>Optimizer<br>H100-hours</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div></section>
    <section><h2>Does the full context help on the same targets?</h2>
    <p>Full minus 4K loss in nats per target on 40 packed histories. Positive means the full context hurt prediction. Whiskers show paired 95% intervals. These cases span packed documents.</p>
    {contrast}</section>
    <section><h2>Does the second read earn its training cost?</h2>
    <p>Relative reduction in ordinary 16K loss against the corresponding one-read model, at the same interpolated optimizer budget. Positive favors two reads. Whiskers show paired 95% intervals.</p>
    {work}</section>
    <section><h2>How large is the gap to Qwen3.5-4B?</h2>
    <p>Bits per UTF-8 target byte on 16 shared 4K texts. Lower is better. The four domains receive equal weight. Model sizes and training exposure differ.</p>
    {bars}</section>
    </article>"""


CSS = """
:root{color:#162e46;background:#f3f6f7;font:16px/1.5 system-ui,sans-serif}
*{box-sizing:border-box}body{margin:0}main{max-width:1020px;padding:clamp(14px,4vw,40px);margin:auto}
header,.meta{font-size:.8rem;letter-spacing:.03em;color:#34626f;font-weight:650}
header{display:flex;justify-content:space-between;gap:.7rem;flex-wrap:wrap;text-transform:uppercase}
h1,h2{line-height:1.15;margin:1rem 0 .65rem;letter-spacing:-.03em}h1{font-size:clamp(2rem,5vw,2.7rem)}
h2{font-size:clamp(1.13rem,3vw,1.38rem);margin-top:0}
p{font-size:.94rem;color:#455c6d;margin:.4rem 0 1rem;max-width:84ch}
input{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
input+label{cursor:pointer;display:inline-block;padding:.54rem 1.2rem;font-weight:660;
background:white;border:1px solid #b5c7d1;border-radius:.5rem;margin:.25rem .24rem .65rem 0}
input:checked+label{background:#163b53;color:white;border-color:#163b53}
input:focus-visible+label{outline:3px solid #b56311;outline-offset:2px}
article{font-variant-numeric:tabular-nums;display:none}.meta{margin:.45rem 0 .95rem}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:.75rem}
.cards>div,section{background:white;border:1px solid #dae3e6;border-radius:12px;padding:1.1rem}
.cards>div{background:#e6f2ef;border-color:#cce1db;display:grid;align-content:space-between}
.cards small{color:#2a5861}.cards b{font-size:1.15rem;margin-top:.35rem}
section{margin:1rem 0;padding:clamp(14px,3vw,25px)}.scroll{width:100%;overflow-x:auto}
table{border-spacing:0;min-width:760px;width:100%;font-size:.9rem}
th,td{text-align:right;padding:.47rem .38rem;border-bottom:1px solid #e5ebef}
thead th{color:#426279;font-weight:600;font-size:.81rem;line-height:1.24}
th:first-child{text-align:left;position:sticky;left:0;background:white}
.effect,.key{display:grid;grid-template-columns:40px minmax(180px,1fr) 250px;
gap:15px;align-items:center}.effect{margin:.55rem 0;font-size:.925rem}
.effect>span{text-align:right}.rail{height:1.65rem;position:relative;background:#f2f6f7}
.rail i,.rail span,.rail b{display:block;position:absolute}
.zero,.target{height:100%;top:0;border-left:1.5px solid #667680}
.target{border-left:2px dashed #2767a1}
.rail span{top:50%;width:11px;height:11px;background:currentColor;
border:1px solid white;border-radius:50%;transform:translate(-50%,-50%)}
.rail b{top:50%;height:3px;margin-top:-1.5px;background:currentColor}
.rail b:before,.rail b:after{content:"";position:absolute;top:-4px;width:2px;height:11px;background:currentColor}
.rail b:after{right:0}.positive{color:#006e62}.negative{color:#ae5225}.unclear{color:#506575}
.key{font-size:.76rem;color:#4b6275}.key div{display:flex;justify-content:space-between}
.forest{margin:1.12rem 0 .65rem}.bar{display:grid;grid-template-columns:109px 1fr 76px;
gap:12px;align-items:center;margin:.55rem 0;font-size:.91rem}.bar div{background:#f2f6f7}
.bar i{background:#407697;height:13px;display:block}.bar:first-of-type i{background:#007665}
.bar span{text-align:right}footer{font-size:.84rem;color:#425d6e}
@media(max-width:710px){.cards{grid-template-columns:1fr;gap:.44rem}.cards>div{padding:.66rem .8rem;
display:flex;align-items:center;justify-content:space-between;gap:12px}.cards b{margin:0;font-size:1rem}
.effect,.key{grid-template-columns:26px 1fr;gap:3px 8px}.effect>span{grid-column:2;font-size:.82rem}
input+label{padding:.5rem .66rem}.bar{grid-template-columns:92px 1fr 60px;font-size:.81rem;gap:6px}
.cards small{max-width:55%}.key{font-size:.7rem}p{font-size:.87rem}.meta{font-size:.76rem}}
@media print{section,.cards{break-inside:avoid}label{display:none}*{print-color-adjust:exact}}
"""


def html(items):
    items = readout(items)
    axes = (scale(items, False), scale(items, True))
    rules = []
    picks = []
    sections = []
    for d in items:
        k = d["step"]
        rules.append(f"#s{k}:checked ~ #p{k}" + "{display:block}")
        flag = " checked" if d == items[-1] else ""
        label = {65536: "65K", 131072: "131K", 262144: "262K", 524288: "524K"}[
            d["width"]
        ]
        picks.append(
            f'<input type="radio" name="stage" id="s{k}"{flag}><label for="s{k}">{label}</label>'
        )
        sections.append(panel(d, *axes))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>LaLand-V2 · Matched development results</title>
<style>{CSS}{' '.join(rules)}</style></head>
<body><main>
<header><span>LaLand-V2 &nbsp; / &nbsp; Cycle 4</span><span>200.7M parameters · Seed 42 · Development</span></header>
<h1>What changes with a second read?</h1>
<p>F uses a flat model. H uses separate high and low modules. The suffix 1 or 2 counts reads on the same memory. The second read changes the query and reuses the same pages. Choose a training stage to compare all four readers at equal exposure.</p>
{''.join(picks)}
{''.join(sections)}
<footer>Use the full and 4K columns within a stage to measure context value. Across stages both the training exposure and evaluated context change. Repeated measurements share examples. The intervals describe this development sample and one training seed. No sealed split was used.</footer>
</main></body></html>
"""


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("format", choices=("csv", "html"))
    choice = p.parse_args().format
    print((table if choice == "csv" else html)(endpoints()), end="")
