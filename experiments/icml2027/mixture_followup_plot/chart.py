"""An aligned interval plot and a script-free, reflowing document."""

from html import escape
from math import ceil, floor, fsum, isclose, isfinite, log10
from typing import NamedTuple

INK, SOFT, GRID = "#102837", "#425c6c", "#d4dfe5"
BLUE, TEAL, RUST = "#1c6398", "#007560", "#9a5416"
GROUPS = ((64, "First 64", BLUE), (172, "Other 172", TEAL))
ROWS = (("contextual", "Contextual alone", "No transferred head"),
        ("plain.final", "Plain final", "25% Plain after two reads"),
        ("credit.initial", "Credit initial", "25% Credit after one read"))
TARGET = "credit.final"
TITLE = "How much does the Credit blend add?"
SCOPE = "Frozen F2 at step 11,778  ·  16K histories  ·  256 targets each  ·  Familiar development text"
RULE = ("Credit final mixes 75% contextual and 25% Credit probabilities after two external reads. "
        "Positive gains favor this blend.")
NOTES = (
    "Whiskers show paired pointwise 95% intervals. The dashed line marks the 0.010-nat practical threshold.",
    "Wins count histories with lower mean loss. The combined column weights the two means by 64 and 172 histories.",
    "Intervals and tests stay separate. These reused groups cannot establish held-out gains or lower serving cost.",
)


class Point(NamedTuple):
    gain: float
    low: float
    high: float
    wins: int
    ties: int
    losses: int
    baseline: float
    final: float


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent fixed-weight comparison")


def _number(x):
    _check(type(x) in (int, float) and isfinite(x))
    return x


def _read(record, n, key):
    _check(type(record["n"]) is int and record["n"] == n)
    a, b = (_number(record["means"][k]) for k in (key, TARGET))
    r = record["loss"][TARGET + " vs " + key]
    value = _number(r["mean"])
    _check(min(a, b) >= 0 and isclose(a - b, value, abs_tol=2e-12, rel_tol=0))
    low, high = map(_number, r["ci95"])
    _check(low <= high)
    counts = [r[k] for k in ("wins", "ties", "losses")]
    _check(all(type(x) is int and x >= 0 for x in counts) and sum(counts) == n)
    return Point(value, low, high, *counts, a, b)


def _points(primary, rest):
    try:
        return [(_read(primary, 64, k), _read(rest, 172, k)) for k, _, _ in ROWS]
    except (KeyError, TypeError, OverflowError) as e:
        raise ValueError("Malformed fixed-weight aggregate") from e


def _combined(pair):
    # Only the point estimate has a combined representation.
    return fsum(n * p.gain for (n, _, _), p in zip(GROUPS, pair)) / 236


def _summary(rows):
    if (all(p.gain > .01 for p in rows[0])
            and all(0 < p.gain < .01 for pair in rows[1:] for p in pair)):
        return "Blending saved over 0.010 nats in both groups. Switching from Plain to Credit added less."
    return "The first comparison measures blending. The other two hold the 25% weight fixed."


def _axis(rows):
    values = [x for pair in rows for p in pair for x in (p.low, p.gain, p.high)]
    low, high = min(0., *values), max(.010, *values)
    target = (high - low) / 6
    unit = 10 ** floor(log10(target))
    step = next(q * unit for q in (1, 2, 5, 10) if q * unit >= target)
    return [i * step for i in range(floor(low / step), ceil(high / step) + 1)]


def _x(ticks, x):
    return (x - ticks[0]) * 352 / (ticks[-1] - ticks[0])


def _interval(p):
    return f"[{p.low:.6f}, {p.high:.6f}]"


def _mark(p, j, y, ticks):
    _, label, color = GROUPS[j]
    a, b, m = (_x(ticks, v) for v in (p.low, p.high, p.gain))
    shape = (f'<circle cx="{m:.3f}" cy="{y}" r="5.8"/>' if not j else
             f'<rect x="{m - 5.5:.3f}" y="{y - 5.5}" width="11" height="11" rx="1"/>')
    return (f'<g fill="{color}"><title>{label} · {p.gain:+.6f} {_interval(p)} · {p.wins} wins</title>'
            f'<path d="M{a:.3f} {y}H{b:.3f} M{a:.3f} {y-6}v12 M{b:.3f} {y-6}v12" '
            f'fill="none" stroke="{color}" stroke-width="2.6"/>'
            f'<g stroke="#fff" stroke-width="1.2">{shape}</g></g>')


def _text(x, y, label, size=15, color=INK, weight=400, align="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{align}">{escape(label)}</text>')


def _grid(ticks, top, bottom):
    items = []
    for tick in ticks:
        x = round(_x(ticks, tick), 3)
        color = "#879ca6" if tick == 0 else GRID
        items.append(f'<path d="M{x} {top}V{bottom}" stroke="{color}"/>')
        col = RUST if abs(tick - .01) < 1e-10 else SOFT
        items.append(_text(x, top - 9, f"{tick:.3f}", 12, col, 600, "middle"))
    x = _x(ticks, .010)
    items.append(f'<path d="M{x:.3f} {top}V{bottom}" stroke="{RUST}" '
                 'stroke-width="1.7" stroke-dasharray="5 4"/>')
    return "\n".join(items)


def _svg(rows):
    ticks = _axis(rows)
    detail = " ".join(
        f"Compared with {name}. "
        + " ".join(f"{label}. Gain {p.gain:+.6f} {_interval(p)}. Won {p.wins} of {n}."
                   for (n, label, _), p in zip(GROUPS, pair))
        + f" Combined mean {_combined(pair):+.6f}."
        for (_, name, _), pair in zip(ROWS, rows))
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 700" '
        'width="1240" height="700" role="img" aria-labelledby="mix-title mix-desc" '
        'style="display:block;width:100%;height:auto;font-variant-numeric:tabular-nums" '
        'font-family="DejaVu Sans,Arial,sans-serif">',
        f'<title id="mix-title">{TITLE}</title>',
        f'<desc id="mix-desc">{SCOPE}. {RULE} Loss reductions in nats per target. '
        f'{detail} {_summary(rows)} {" ".join(NOTES)}</desc>',
        '<rect width="1240" height="700" fill="#fff"/>',
        _text(32, 37, SCOPE, 15, TEAL, 700),
        _text(32, 86, TITLE, 34, INK, 700),
        _text(32, 120, RULE, 16, SOFT),
        '<path d="M32 145H1208" stroke="#8da5b1"/>',
        _text(32, 174, "Compared with", 15, weight=700),
        _text(229, 174, "Histories", 15, weight=700),
        _text(512, 174, "Loss saved in nats per target", 15, INK, 700, "middle"),
        '<rect x="1100" y="154" width="112" height="376" rx="6" fill="#edf4f6"/>',
    ]
    for x, title in ((749, "Gain"), (905, "Pointwise 95%"), (1052, "Wins"), (1156, "Combined")):
        out.append(_text(x, 174, title, 14, INK, 700, "middle"))
    out.append(_text(1156, 199, "236 histories", 12, SOFT, 400, "middle"))
    out.append(f'<g transform="translate(336 0)">{_grid(ticks, 213, 523)}</g>')
    for i, ((_, name, note), pair) in enumerate(zip(ROWS, rows)):
        center = 262 + i * 105
        out.extend([_text(32, center - 3, name, 17, weight=700),
                    _text(32, center + 19, note, 13, SOFT),
                    _text(1156, center + 6, f"{_combined(pair):+.6f}", 15, INK, 700, "middle")])
        for j, (p, (n, label, color)) in enumerate(zip(pair, GROUPS)):
            y = center - 20 + j * 40
            out.extend([
                _text(229, y + 5, label, 14, color, 700),
                f'<g transform="translate(336 0)">{_mark(p, j, y, ticks)}</g>',
                _text(749, y + 5, f"{p.gain:+.6f}", 15, color, 700, "middle"),
                _text(905, y + 5, _interval(p), 14, INK, 400, "middle"),
                _text(1052, y + 5, f"{p.wins} / {n}", 14, INK, 600, "middle"),
            ])
        if i < 2:
            out.append(f'<path d="M32 {center + 52}H1208" stroke="{GRID}"/>')
    out.extend(['<path d="M32 541H1208" stroke="#8da5b1"/>',
                _text(32, 580, _summary(rows), 19, INK, 700)])
    out.extend(_text(32, 613 + 28 * i, line, 15, SOFT) for i, line in enumerate(NOTES))
    return "\n".join([*out, "</svg>", ""])


def svg(primary, rest):
    """Return a standalone, scalable SVG with a common loss axis."""
    return _svg(_points(primary, rest))


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f6f7;color:#102837;font:16px/1.5 system-ui,sans-serif}
main{max-width:1240px;margin:auto;padding-bottom:2rem;background:white}
.compact{display:none}
h1,h2{line-height:1.15;margin:.45em 0}
p{margin:.45rem 0;color:#425c6c}
small{color:#425c6c;font-size:.88rem}
details{margin:0 2rem;border-top:1px solid #bcccd4}
summary{cursor:pointer;font-weight:650;padding:.9rem 0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
caption{text-align:left;padding:.25rem 0 .9rem}
th,td{padding:.5rem;text-align:right;border-bottom:1px solid #d4dfe5;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
tbody tr:nth-child(odd){background:#f3f8f9}
@media screen and (max-width:1000px){
  .wide{display:none}
  .compact{display:block;max-width:610px;margin:auto;padding:1rem;font-variant-numeric:tabular-nums}
  .compact>small{font-weight:650;color:#007560}
  h1{font-size:clamp(1.6rem,5vw,2.1rem)}
  h2{font-size:1.2rem}
  article,footer{margin-top:1rem;border-top:1px solid #bcccd4;padding-top:.4rem}
  article svg{display:block;width:100%;height:auto;margin:.6rem auto}
  .pair{display:flex;flex-wrap:wrap;gap:.25rem 1rem;justify-content:space-between;
        align-items:baseline;border-bottom:1px solid #edf4f6;padding:.45rem 0}
  .pair>div:last-child{text-align:right;margin-left:auto}
  .pair small{display:block}
  .combined{padding:.5rem;background:#edf4f6;text-align:right}
  details{max-width:610px;padding:0 1rem;margin:auto}
}
@media print{main{padding:0}details{display:none}}
"""


def _compact(rows):
    ticks = _axis(rows)
    out = ['<div class="compact">', f'<small>{SCOPE}</small><h1>{TITLE}</h1><p>{RULE}</p>',
           '<p>Loss saved in nats per target with paired pointwise 95% intervals.</p>']
    for (_, name, caption), pair in zip(ROWS, rows):
        out.extend([f'<article><h2>Compared with {name}</h2><small>{caption}</small>',
                    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-23 0 398 96" aria-hidden="true">',
                    _grid(ticks, 23, 93), _mark(pair[0], 0, 41, ticks),
                    _mark(pair[1], 1, 76, ticks), '</svg>'])
        for j, (point, (n, group, color)) in enumerate(zip(pair, GROUPS)):
            symbol = "●" if j == 0 else "■"
            out.append(f'<div class="pair"><div><b style="color:{color}">{symbol} {group}</b>'
                       f'<small>{point.wins} / {n} wins</small></div>'
                       f'<div><strong style="color:{color}">{point.gain:+.6f}</strong>'
                       f'<small>{_interval(point)}</small></div></div>')
        out.append('<p class="combined">Combined mean across 236 histories '
                   f'<strong>{_combined(pair):+.6f}</strong></p></article>')
    out.append(f'<footer><h2>{_summary(rows)}</h2>')
    out.extend(f"<p>{s}</p>" for s in NOTES)
    return "\n".join([*out, "</footer></div>"])


def html(primary, rest):
    """Return an offline HTML document. No original record is embedded."""
    rows = _points(primary, rest)
    body = []
    for (_, name, _), pair in zip(ROWS, rows):
        for point, (_, group, _) in zip(pair, GROUPS):
            body.append(f'<tr><th scope="row">{name}</th><td>{group}</td>'
                        f'<td>{point.baseline:.6f}</td><td>{point.final:.6f}</td>'
                        f'<td>{point.wins}</td><td>{point.ties}</td><td>{point.losses}</td></tr>')
    return "\n".join([
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{TITLE}</title><style>{_STYLE}</style></head><body><main>',
        '<div class="wide">', _svg(rows), '</div>', _compact(rows),
        '<details><summary>Inspect the losses and counts</summary>',
        '<div class="scroll" tabindex="0" role="region" aria-label="Paired reader losses">',
        '<table><caption>Comparator loss minus Credit final loss gives the gain in nats per target. '
        'Wins, ties and losses count histories for Credit final.</caption><thead><tr>',
        '<th>Compared with</th><th>Group</th><th>Comparator</th><th>Credit final</th>'
        '<th>Wins</th><th>Ties</th><th>Losses</th></tr></thead>',
        '<tbody>', *body, '</tbody></table></div></details></main></body></html>', "",
    ])
