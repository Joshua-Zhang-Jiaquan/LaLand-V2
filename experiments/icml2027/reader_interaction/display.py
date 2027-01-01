"""A standalone panel selector for the point estimates and joint bands."""

from math import ceil, floor, log10

from .table import STAGES, verified

PANES = (
    ("ordinary", "full", "Ordinary · 16K", "Ordinary text", "256 documents across English, Chinese, math and QA. Scoring ends at 16K for every training stage."),
    ("ordinary", "short", "Ordinary · 4K", "Ordinary text at 4K", "The same targets and models, with only 4,096 positions visible."),
    ("ordinary", "gain", "Ordinary · extra", "Does extra history help on ordinary text?", "Subtract the 4K effect from the 16K effect on the same 256 documents."),
    ("constructed", "full", "Packed · full", "Packed histories", "40 English and Chinese histories. Each stage scores up to its own training width."),
    ("constructed", "short", "Packed · 4K", "Packed histories at 4K", "The same 40 suffixes and models, with only 4,096 positions visible."),
    ("constructed", "gain", "Packed · extra", "Does extra history help on packed text?", "Subtract the 4K effect from the effect at each stage’s training width."),
    ("revision", "latest", "Latest answer", "Using a newer value", "40 prompts. A second value for the same key appears close to the request."),
    ("revision", "avoid_stale", "Avoid stale", "Avoiding the older value", "40 prompts. An answer can match neither the old nor the new value."),
)
LINE = {
    "flat": ("Flat", "#067462"),
    "hierarchy": ("H/L", "#994509"),
    "interaction": ("Difference", "#364d94"),
}
CENTER, HALF = 447, 228


def limit(values):
    edge = max(map(abs, values))
    if edge == 0:
        return 1.0
    quantum = 10.0 ** floor(log10(edge)) / 2
    return ceil(edge / quantum) * quantum


def panel(data, index):
    task, field, name, title, note = PANES[index]
    percent = task == "revision"
    precision, scale = (1, 100.) if percent else (5, 1.)
    units = "Percentage points" if percent else "Nats saved per target"
    rows = {n: group[task]["outcomes"][field] for n, group in data.items()}
    bound = limit([v * scale for r in rows.values() for k in LINE for v in r[k]["simultaneous95"]])

    def pos(x):
        return CENTER + HALF * scale * x / bound

    def label(v):
        return f"{v * scale:+.{precision}f}".replace("-", "−")

    height = 88 + 114 * len(rows)
    out = [
        f'<svg viewBox="0 0 1024 {height}" width="1024" height="{height}" '
        'xmlns="http://www.w3.org/2000/svg" role="img" font-family="Helvetica, Arial, sans-serif" '
        'font-size="16" fill="#172942">',
        f"<title>{title}. {units}. Positive simple effects favor two queries.</title>",
        f'<rect width="1024" height="{height}" fill="#ffffff"/>',
        '<text x="16" y="30" font-size="14">TRAIN WIDTH</text>',
        '<text x="115" y="30" font-size="14">EFFECT</text>',
        f'<text x="{CENTER}" y="30" text-anchor="middle">{units}</text>',
        '<text x="736" y="30">Mean</text><text x="823" y="30">Joint 95% band</text>',
    ]
    for j in range(len(rows)):
        if j % 2 == 0:
            out.append(f'<rect x="6" y="{75+114*j}" width="1012" height="114" fill="#f3f7fa"/>')
    for i in (-2, -1, 0, 1, 2):
        x = CENTER + HALF * i / 2
        guide = "#8497ac" if i == 0 else "#d7e1eb"
        tick = f"{i * bound / 2:+.5g}".replace("-", "−") if i else "0"
        out.append(f'<text x="{x}" y="60" fill="#415a75" text-anchor="middle">{tick}</text>')
        out.append(f'<line x1="{x}" y1="70" x2="{x}" y2="{height-9}" stroke="{guide}"/>')
    for j, (step, row) in enumerate(rows.items()):
        y = 100 + j * 114
        _, width, count = STAGES[step]
        out.extend([
            f'<text x="16" y="{y+19}" font-weight="bold">{width:,}</text>',
            f'<text x="16" y="{y+42}" font-size="14" fill="#52657a">{count / 10**9:.3f}B</text>',
        ])
        for k, (key, (reader, color)) in enumerate(LINE.items()):
            t = y + 32 * k
            m = row[key]["mean"]
            a, b = row[key]["simultaneous95"]
            l, r, cx = pos(a), pos(b), pos(m)
            out.extend([
                f'<g id="m-{index}-{step}-{key}" fill="{color}">',
                f'<title>{width:,} · {reader} · {label(m)} [{label(a)}, {label(b)}]</title>',
                f'<text x="115" y="{t+5}">{reader}</text>',
                f'<line x1="{l:.4f}" y1="{t}" x2="{r:.4f}" y2="{t}" stroke="{color}" stroke-width="2.4"/>',
                f'<path d="M {l:.4f} {t-5} v 10 M {r:.4f} {t-5} v 10" fill="none" stroke="{color}" stroke-width="2"/>',
                f'<circle cx="{cx:.4f}" cy="{t}" r="5.6" stroke="#ffffff" stroke-width="1.4"/>',
                f'<text x="790" y="{t+5}" text-anchor="end" font-weight="bold">{label(m)}</text>',
                f'<text x="806" y="{t+5}" fill="#263e59">[{label(a)}, {label(b)}]</text></g>',
            ])
    return "".join(out) + "</svg>"


CSS = """
*{box-sizing:border-box}
body{background:#eff4f7;color:#15283d;margin:0;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:24px auto;padding:clamp(14px,3vw,40px);background:white;border-radius:16px}
h1,h2{line-height:1.2;margin:.45em 0}
h1{font-size:clamp(27px,3.1vw,37px);letter-spacing:-.03em}
h2{font-size:23px} p{margin:8px 0 16px;max-width:96ch}
small,footer{color:#435c72;font-size:14px}
small{letter-spacing:.08em;font-weight:700}
label{cursor:pointer;display:inline-block;margin:0 4px 6px 0;background:#eaf0f5;
padding:8px 13px;border-radius:7px;font-size:15px;font-weight:600}
input{position:absolute;opacity:0;width:1px;height:1px}
input:checked+label{background:#153b54;color:white}
input:focus-visible+label{outline:3px solid #c16621;outline-offset:1px}
section{display:none;margin-top:18px}footer{border-top:1px solid #d7e1eb;padding-top:14px}
figure{margin:6px 0 17px;overflow:auto}svg{display:block;width:100%;min-width:850px;height:auto}
"""


def render(data):
    links, parts, style = [], [], [CSS]
    for i, (task, field, name, title, note) in enumerate(PANES):
        mark = " checked" if i == 0 else ""
        links.append(f'<input type="radio" id="r{i}" name="outcome"{mark}><label for="r{i}">{name}</label>')
        style.append(f"#r{i}:checked~#p{i}" + "{display:block}")
        parts.append(f'<section id="p{i}"><h2>{title}</h2><p>{note}</p>'
                     f'<figure tabindex="0">{panel(data, i)}</figure></section>')
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>LaLand-V2 · Effect of a second read</title><style>' + "".join(style)
        + '</style><main><small>LALAND-V2  /  DEVELOPMENT  /  SEED 42</small>'
        '<h1>What changes with a second query?</h1>'
        '<p>For Flat and H/L, positive values favor the two-query reader. '
        'Difference subtracts the flat effect from the H/L effect. A negative difference '
        'means the second query helped less or hurt more in H/L.</p>'
        + "".join(links + parts)
        + '<footer>Training width is shown in positions, with cumulative training exposure below it. '
        'The axis changes with the selected outcome. Bars give approximate simultaneous 95% bands '
        'for one panel at one stage, using 10,000 paired resamples of documents within domains. '
        'Some targets recur across stages. The bands omit variation across seeds. '
        'Readers are matched by training positions. Their computation times can differ.</footer>'
        '</main></html>\n'
    )


if __name__ == "__main__":
    print(render(verified()), end="")
