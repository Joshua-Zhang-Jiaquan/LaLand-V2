"""Scalable and reflowing views of the registered crossed-history loss family."""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from html import escape
from math import isclose, isfinite
from typing import NamedTuple

INK, SOFT, GRID = "#102837", "#465d6b", "#cedce1"
TEAL, BLUE, RUST = "#006b5a", "#1c6090", "#914910"
PAIRS = (
    ("L4", "LX", "Extend lexical lookup"),
    ("S4", "SX", "Extend lookup with gate"),
    ("R4", "RL", "Older words, local keys"),
    ("A4", "AL", "Same, separate confidence"),
    ("RL", "RA", "Add aligned older keys"),
    ("AL", "AA", "Same, separate confidence"),
    ("RP", "RA", "Realign the rotated keys"),
    ("AP", "AA", "Same, separate confidence"),
    ("RL", "R16", "Local keys vs full reader"),
    ("RA", "R16", "Archive vs full reader"),
    ("C4_16", "RL", "Against calibrated copy"),
    ("SX", "RL", "Against the shared gate"),
)
KEYS = (
    ("RL", "Local keys", "Only the most recent 4K keys"),
    ("RA", "Aligned archive", "Add 12,288 earlier keys"),
    ("RP", "Rotated placebo", "Rotate older keys by 6,144"),
    ("R16", "Full reader", "16K neural input and keys"),
)
TITLE = "What changes with older words and archived keys?"
SCOPE = "Frozen F2   /   64 reused development histories   /   256 targets each   /   16,384 paired predictions"
RULE = "Loss on the left minus loss on the right, in nats per target. Positive values favor the right reader."
CONTEXT = "RL, RA and RP all use a 4K neural input and 16K lexical lookup. Only the earlier semantic keys change."
NOTES = (
    "Joint 95% bands cover all 12 contrasts using 20,000 paired history resamples within domains.",
    "Checks use unrounded bounds. Hollow points mark constant contrasts, which cannot pass. The tolerance concerns only row 9.",
    "One seed and reused text cannot establish causal use of distant evidence, held-out performance or a serving speedup.",
)
SPAN = 462


class Row(NamedTuple):
    name: str
    detail: str
    mean: float
    low: float
    high: float
    constant: bool


class Check(NamedTuple):
    key: str
    title: str
    numbers: str
    rule: str
    observation: str
    passed: bool


def _num(x):
    """Reserve a fixed column independent of sign or order of magnitude."""
    if x == 0:
        return "0.000000"
    if 1e-6 <= abs(x) < 1000:
        return f"{x:+.6f}"
    return f"{x:+.2e}"


def _checks(rows):
    local, archive, rotated, gap, gate = (rows[i] for i in (2, 4, 6, 8, 11))

    def positive(row):
        return not row.constant and row.low > 0

    def benefit(key, title, number, row):
        return Check(key, title, number, "Mean ≥ 0.010 and lower > 0",
                     f"{_num(row.mean)} and {_num(row.low)}", positive(row) and row.mean >= .01)

    return (
        benefit("local_history", "Older words with local keys", "3", local),
        Check("retains_full", "RL − R16 tolerance", "9", "Upper < 0.050",
              f"Upper {_num(gap.high)}", not gap.constant and gap.high < .05),
        benefit("archive", "Adding archived keys", "5", archive),
        Check("alignment", "Archive alignment", "5 and 7", "Both lower bounds > 0",
              f"{_num(archive.low)} and {_num(rotated.low)}", positive(archive) and positive(rotated)),
        benefit("beyond_lexical", "Beyond the shared gate", "12", gate),
    )


def _need(ok):
    if not ok:
        raise ValueError("inconsistent crossed-history plot input")


def _number(x):
    _need(type(x) in (float, int) and isfinite(x))
    return x


def _read(mid):
    """Use simultaneous bands and verify contrast identities before drawing."""
    try:
        _need((mid["documents"], mid["targets"], mid["draws"], mid["seed"]) ==
              (64, 16384, 20000, 177313))
        _need(len(mid["effects"]) == 12 and not mid["interactions"])
        levels = {r["path"]: _number(r["mean"]) for r in mid["losses"]}
        _need(len(levels) == len(mid["losses"]) and min(levels.values()) >= 0)
        rows = []
        for (a, b, label), effect in zip(PAIRS, mid["effects"], strict=True):
            _need((effect["left"], effect["right"]) == (a, b))
            mean = _number(effect["mean"])
            _need(isclose(levels[a] - levels[b], mean, abs_tol=2e-12, rel_tol=0))
            low, high = map(_number, effect["simultaneous"])
            sd = _number(effect["sd"])
            constant = effect["descriptive"]
            _need(sd >= 0 and constant is (sd == 0) and low <= mean <= high)
            half = 0. if constant else sd * _number(mid["critical"])
            _need(isclose(mean - half, low, abs_tol=2e-12, rel_tol=0) and
                  isclose(mean + half, high, abs_tol=2e-12, rel_tol=0))
            rows.append(Row(f"{a} − {b}", label, mean, low, high, constant))
        if all(r.constant for r in rows):
            _need(mid["critical"] is None)
        else:
            _need(mid["critical"] > 0)
        checks = _checks(rows)
        _need(set(mid["checks"]) == {c.key for c in checks})
        _need(all(mid["checks"][c.key] is c.passed for c in checks))
        return rows, checks
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("malformed crossed-history aggregate") from exc


def _axis(rows):
    """One linear scale spanning zero and every interval, with at most eight ticks."""
    low = Decimal(str(min(0, *(r.low for r in rows))))
    high = Decimal(str(max(0, *(r.high for r in rows))))
    if low == high:
        low, high = Decimal("-.01"), Decimal(".01")
    target = (high - low) / 6
    unit = Decimal(10) ** target.adjusted()
    step = next(unit * m for m in (1, 2, 5, 10) if unit * m >= target)
    start = int((low / step).to_integral_value(rounding=ROUND_FLOOR))
    stop = int((high / step).to_integral_value(rounding=ROUND_CEILING))
    return [step * i for i in range(start, stop + 1)]


def _x(ticks, v):
    return float((Decimal(str(v)) - ticks[0]) * SPAN / (ticks[-1] - ticks[0]))


def _tick(v):
    if v == 0:
        return "0"
    short = format(v.normalize(), "f")
    return short if len(short) <= 8 else format(v.normalize(), "e")


def _text(x, y, label, size=15, color=INK, bold=False, align="start", mono=False):
    font = ' font-family="DejaVu Sans Mono,monospace"' if mono else ""
    return (f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}"{font}>{escape(label)}</text>')


def _grid(ticks, top, bottom):
    items = []
    for v in ticks:
        x = round(_x(ticks, v), 3)
        color, width = (GRID, 1) if v else (SOFT, 1.7)
        items.append(f'<path d="M{x} {top}V{bottom}" stroke="{color}" stroke-width="{width}"/>')
        items.append(_text(x, top - 9, _tick(v), 12, SOFT, not v, "middle", True))
    return "\n".join(items)


def _exact(row):
    return f"{row.name}   {row.mean} [{row.low}, {row.high}]" + (" (constant)" if row.constant else "")


def _bar(row, ticks, y):
    x, lo, hi = (_x(ticks, v) for v in (row.mean, row.low, row.high))
    color = BLUE if row.name == "RL − R16" else TEAL
    fill, stroke = ("white", SOFT) if row.constant else (color, "white")
    return (f'<g><title>{escape(_exact(row))}</title>'
            f'<path class="band" d="M{lo:.3f} {y}H{hi:.3f} M{lo:.3f} {y-6}v12 M{hi:.3f} {y-6}v12" '
            f'stroke="{color}" stroke-width="2.5" fill="none"/>'
            f'<circle cx="{x:.3f}" cy="{y}" r="5.6" fill="{fill}" stroke="{stroke}" stroke-width="1.7"/></g>')


def _status(check):
    return "Met" if check.passed else "Unmet"


def _svg(rows, checks):
    ticks = _axis(rows)
    description = " ".join([SCOPE, RULE, CONTEXT, *(_exact(r) for r in rows),
                            *(f"{c.title}. {c.rule}. {_status(c)}." for c in checks), *NOTES])
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="ch-title ch-desc" '
        'viewBox="0 0 1280 1096" width="1280" height="1096" '
        'font-family="DejaVu Sans,Arial,sans-serif" style="width:100%;height:auto;display:block">',
        f'<title id="ch-title">{TITLE}</title><desc id="ch-desc">{escape(description)}</desc>',
        '<rect width="1280" height="1096" fill="#fff"/>',
        _text(32, 32, SCOPE, 15, TEAL, True), _text(32, 76, TITLE, 32, bold=True),
        _text(32, 106, CONTEXT, 16, SOFT),
        '<rect x="32" y="126" width="1216" height="65" rx="5" fill="#edf4f6"/>',
    ]
    for i, (tag, title, description) in enumerate(KEYS):
        x = 48 + 304 * i
        out.extend([_text(x, 151, f"{tag}   {title}", 16, INK, True),
                    _text(x, 174, description, 14, SOFT)])
    out.extend([
        _text(32, 220, "Row", 13, SOFT, True), _text(85, 220, "Contrast", 14, INK, True),
        _text(222, 220, "Comparison", 14, INK, True),
        _text(671, 220, "Nats per target", 14, INK, True, "middle"),
        '<rect x="32" y="574" width="1216" height="34" rx="4" fill="#eaf3fc"/>',
        '<path d="M32 408H1248 M32 566H1248" stroke="#cedce1"/>',
        f'<g transform="translate(440 0)">{_grid(ticks, 256, 716)}</g>',
    ])
    for x, label in ((969, "Mean"), (1086, "Lower"), (1203, "Upper")):
        out.append(_text(x, 220, label, 14, bold=True, align="middle"))
    out.append(_text(1144, 244, "Joint 95% bounds", 13, SOFT, False, "middle"))
    for i, row in enumerate(rows):
        y = 275 + i * 36 + i // 4 * 14
        color = BLUE if i == 8 else INK
        out.extend([
            _text(48, y + 5, str(i+1), 14, SOFT, False, "middle"),
            _text(85, y + 5, row.name, 15, color, True),
            _text(222, y + 5, row.detail, 14, SOFT),
            f'<g transform="translate(440 0)">{_bar(row, ticks, y)}</g>',
        ])
        for x, value in ((969, row.mean), (1086, row.low), (1203, row.high)):
            out.append(_text(x, y + 5, _num(value), 14, color, x == 969, "middle", True))
    out.extend([
        _text(32, 741, RULE, 15, SOFT),
        '<path d="M32 761H1248" stroke="#8aa6b1"/>',
        _text(32, 797, "Five development checks", 20, bold=True),
        _text(349, 797, "Rows", 14, SOFT, True), _text(468, 797, "Criterion", 14, SOFT, True),
        _text(792, 797, "Observed", 14, SOFT, True),
        _text(1202, 797, "Result", 14, SOFT, True, "middle"),
    ])
    for i, c in enumerate(checks):
        y = 831 + 33 * i
        if c.key == "retains_full":
            out.append(f'<rect x="32" y="{y - 22}" width="1216" height="31" fill="#eaf3fc"/>')
        out.extend([_text(44, y, c.title, 15, BLUE if i == 1 else INK, True),
                    _text(349, y, c.numbers), _text(468, y, c.rule),
                    _text(792, y, c.observation, 14, mono=True),
                    _text(1202, y, _status(c), 15, TEAL if c.passed else RUST, True, "middle")])
    out.append('<path d="M32 984H1248" stroke="#8aa6b1"/>')
    out.extend(_text(32, 1011 + i * 27, note, 15, SOFT) for i, note in enumerate(NOTES))
    return "\n".join([*out, "</svg>", ""])


def svg(mid):
    """Return the standalone chart as text from crossed_history.summarize."""
    return _svg(*_read(mid))


_STYLE = """
*{box-sizing:border-box}
body{margin:0;color:#102837;background:#f4f7f8;font:16px/1.52 system-ui,sans-serif}
main{max-width:1280px;margin:auto;background:white;padding-bottom:1.5rem}
.compact{display:none}
details{margin:0 2rem;border-top:1px solid #c3d2da}
summary{padding:1rem 0;font-weight:650;cursor:pointer}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;white-space:nowrap;padding:.4rem .7rem;border-bottom:1px solid #d4dfe5}
th:first-child{text-align:left}
caption{text-align:left;color:#465d6b;padding-bottom:.5rem}
tbody tr:nth-child(9){background:#eaf3fc}
@media screen and (max-width:1020px){
  .wide{display:none}
  .compact{display:block;max-width:680px;margin:auto;padding:1rem;font-variant-numeric:tabular-nums}
  h1,h2,h3{line-height:1.2;margin:.4rem 0}
  h1{font-size:clamp(1.65rem,5vw,2.15rem)}
  h2{font-size:1.3rem;margin-top:1.5rem}
  h3{font-size:1rem}
  p{color:#465d6b;margin:.6rem 0}
  .scope,.met{color:#006b5a}
  .unmet{color:#914910}
  .scope{font-size:.9rem;font-weight:650}
  ul{padding-left:1.25rem}
  article{border-top:1px solid #d4dfe5;padding:.5rem 0}
  article.focus{background:#eaf3fc}
  article svg{display:block;width:100%;height:auto}
  .value{display:flex;flex-wrap:wrap;gap:.4rem;justify-content:space-between}
  details{max-width:680px;margin:auto;padding:0 1rem}
}
@media print{details{display:none}main{padding-bottom:0}}
"""


def _compact(rows, checks):
    ticks = _axis(rows)
    out = ['<div class="compact">', f'<p class="scope">{SCOPE}</p><h1>{TITLE}</h1><p>{CONTEXT}</p>',
           '<ul>', *(f'<li><b>{tag}</b> · {description}</li>' for tag, _, description in KEYS),
           '</ul>', '<h2>Loss differences with joint 95% bands</h2>', f'<p>{RULE}</p>']
    for i, r in enumerate(rows, 1):
        focus = ' class="focus"' if i == 9 else ''
        note = ' (constant)' if r.constant else ''
        out.extend([f'<article{focus}><h3>{i}. {r.name} · {r.detail}{note}</h3>',
                    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-35 0 532 55" aria-hidden="true">',
                    _grid(ticks, 22, 54), _bar(r, ticks, 38), '</svg>',
                    f'<div class="value"><strong>{_num(r.mean)}</strong>'
                    f'<span>[{_num(r.low)}, {_num(r.high)}]</span></div></article>'])
    out.append('<h2>Five development checks</h2>')
    for c in checks:
        focus = ' class="focus"' if c.key == "retains_full" else ''
        out.append(f'<article{focus}><h3>{c.title} · '
                   f'<span class="{_status(c).lower()}">{_status(c)}</span></h3>'
                   f'<div>{escape(c.rule)}</div><div>Observed {_num_text(c)}</div></article>')
    out.extend(f'<p>{escape(note)}</p>' for note in NOTES)
    return "\n".join([*out, '</div>'])


def _num_text(check):
    label = "rows" if "and" in check.numbers else "row"
    return f"{check.observation} ({label} {check.numbers})"


def html(mid):
    """Return a standalone, script-free document with responsive text and exact limits."""
    rows, checks = _read(mid)
    body = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{TITLE}</title><style>{_STYLE}</style></head><body><main>',
        '<div class="wide">', _svg(rows, checks), '</div>', _compact(rows, checks),
        '<details><summary>Inspect unrounded differences and joint limits</summary>',
        '<div class="scroll" tabindex="0" role="region" aria-label="Unrounded loss differences">',
        '<table><caption>Values are in nats per target. In row 9 the upper bound must be '
        'strictly below 0.05. Passing this check does not establish equivalence.</caption>',
        '<thead><tr><th>Contrast</th><th>Mean</th><th>Lower</th><th>Upper</th>'
        '<th>Constant</th></tr></thead><tbody>',
    ]
    for i, row in enumerate(rows, 1):
        label = "Yes" if row.constant else "No"
        body.append(f'<tr><th scope="row">{i}. {row.name}</th><td>{row.mean}</td>'
                    f'<td>{row.low}</td><td>{row.high}</td><td>{label}</td></tr>')
    body.extend(['</tbody></table></div></details>',
                 '<details><summary>Read the path labels</summary>',
                 '<p>The windows cover 4,096 or 16,384 tokens including the accepted suffix. '
                 'L uses lexical evidence alone and S adds a shared gate. LX and SX extend '
                 'word history from 4K to 16K. C4_16 uses calibrated copy with the same 4K decoder '
                 'and 16K lookup.</p>',
                 '<p>R is the contextual reader. A uses a separately fitted confidence model. '
                 'RL and AL keep local keys. RA and AA use older archived keys as well. RP and AP '
                 'rotate the earlier archive by 6,144 positions while leaving the words in place. '
                 'The archive requires earlier computation and storage.</p></details>',
                 '</main></body></html>', ''])
    return "\n".join(body)
