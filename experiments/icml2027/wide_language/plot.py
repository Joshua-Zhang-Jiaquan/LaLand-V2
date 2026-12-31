"""Draw the completed flat-reader panel from pinned public aggregates.

Run python -BS -m wide_language.plot --sha256 DIGEST [--format markdown]
in experiments/icml2027. Both formats go to stdout. Only the margin receipt
and its published sources are read. Resampling requires the original review.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
STEPS = (11002, 11008, 11136, 11264, 11392, 11394)
DESIGN = "06426df42d8d1167b6f28642b09ebf9759fa42ffbfb623559651c29579eb273e"
CASES = "0ba7384a55db25492083cab59fee4d602cb1850cde54abe528c53f8491a6500e"
TARGET = 0.005
COMMON = dict(
    cases=CASES, split="development", seed=42, draws=10000, documents=256, short_width=4096
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def _pairs(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), "duplicate JSON key")
    return out


def _read(raw):
    return json.loads(raw, object_pairs_hook=_pairs)


def _fields(obj, **values):
    for k, v in values.items():
        require(type(obj[k]) is type(v) and obj[k] == v, f"unexpected {k}")


def number(x):
    require(type(x) in (float, int) and math.isfinite(x), "expected finite number")
    return x


def equal(a, b):
    require(
        math.isclose(number(a), number(b), abs_tol=2e-12, rel_tol=1e-12), "contradictory effect"
    )


def interval(pair):
    require(
        type(pair) is list and len(pair) == 2 and number(pair[0]) <= number(pair[1]),
        "invalid limits",
    )
    return tuple(pair)


@dataclass(frozen=True)
class Point:
    estimate: float
    ci: tuple
    band: tuple


def _series(panel, name):
    critical = number(panel["critical"])
    cells = panel["observations"]
    require(critical > 0 and len(cells) == 6, "missing six-point band")
    out = []
    for step, cell in zip(STEPS, cells, strict=True):
        _fields(cell, step=step)
        mean, se = number(cell["estimate"]), number(cell["se"])
        ci, band = interval(cell["ci95"]), interval(cell["band95"])
        require(se > 0 and band[0] < mean < band[1], "invalid standard error or family limits")
        equal(band[0], mean - critical * se)
        equal(band[1], mean + critical * se)
        # Percentile intervals and symmetric simultaneous bands need not nest.
        if name == "relative":
            _fields(
                cell,
                positive_lower=ci[0] > 0,
                estimate_at_target=mean >= TARGET,
                lower_above_target=ci[0] > TARGET,
            )
        out.append(Point(mean, ci, band))
    return tuple(out)


def _match(report, n, cohort, absolute, relative, context):
    _fields(report, version="wide-ordinary-v1", training_width=131072)
    current, stats = report["current"], report["results"]
    arms = ["F1", "F2"] if cohort == "flat" else ["F1", "F2", "H1", "H2"]
    _fields(
        stats,
        **COMMON,
        arms=arms,
        scoring_width=16384,
        suffix=256,
        targets=dict(all=65536, first=2048, later=63488),
    )
    positions = 6_778_774_528 + (n - 10882) * 16 * 131072
    _fields(current, step=n, positions=positions)
    rows = current["observations"]
    require([r["arm"] for r in rows] == arms, "reader order")
    cells = stats["effects"]["all"]

    def loss(key):
        item = cells[key]
        domains = item["by_domain"]
        require(
            number(item["mean"]) > 0
            and set(domains) == {"english", "chinese", "math", "qa"}
            and all(number(x) > 0 for x in domains.values()),
            "wrong domains",
        )
        equal(item["mean"], math.fsum(domains.values()) / 4)
        return item["mean"]

    a, b = loss("F1_16K"), loss("F2_16K")
    for row, value in zip(rows[:2], (a, b), strict=True):
        _fields(row, step=n, positions=positions)
        equal(row["nll"], value)
    equal(absolute.estimate, a - b)
    equal(relative.estimate, 1 - b / a)
    equal(context.estimate, (loss("F2_4K") - b) - (loss("F1_4K") - a))
    for point, key in ((absolute, "F2_vs_F1"), (context, "F2_vs_F1_context")):
        equal(point.estimate, cells[key]["mean"])
        for actual, earlier in zip(point.ci, interval(cells[key]["ci95"]), strict=True):
            equal(actual, earlier)


def verify(raw, expected, fetch=lambda name: (HERE / name).read_bytes()):
    """Authenticate the margin, analysis source and six paired public reports."""
    require(digest(raw) == expected, "wrong margin SHA-256")
    data = _read(raw)
    _fields(
        data,
        **COMMON,
        version="flat-margin-v1",
        design=DESIGN,
        code=digest(fetch("margin.py")),
        training_width=131072,
        primary_score_width=16384,
        steps=list(STEPS),
        target=TARGET,
    )
    require(all(type(n) is int for n in data["steps"]), "invalid step labels")
    require(digest(fetch("MARGIN.md")) == DESIGN, "different design")
    pins = _read(fetch("pins.json"))
    refs = data["inputs"]
    require(set(refs) == set(map(str, STEPS)), "incomplete sources")
    require(set(data["metrics"]) == {"absolute", "relative", "context"}, "unexpected endpoint")
    values = {k: _series(panel, k) for k, panel in data["metrics"].items()}
    for i, n in enumerate(STEPS):
        ref = refs[str(n)]
        cohort = ref["cohort"]
        require(cohort in ("flat", "all"), "invalid comparison")
        name = f"{cohort}-{n}.json"
        raw_report = fetch(f"evidence/{name}")
        require(digest(raw_report) == pins[name] == ref["report"], "unverified public report")
        _match(_read(raw_report), n, cohort, **{k: v[i] for k, v in values.items()})
    return values["relative"], values["context"]


def _format(value, relative):
    x, digits = (100 * value, 4) if relative else (value, 6)
    if not x:
        return "0"
    if relative and x != 0.5 and round(x, digits) == 0.5:
        return ("<" if x < 0.5 else ">") + "0.5000"
    label = f"{x:+.{digits}f}"
    if len(label) > 9 or not round(x, digits):
        label = f"{x:+.1e}"
    return label.replace("-", "−")


def _summary(relative, context):
    above = sum(p.band[0] > 0 for p in relative)
    hit = sum(p.estimate >= TARGET for p in relative)
    clear = sum(p.band[0] > TARGET for p in relative)
    cross = sum(p.band[0] <= 0 <= p.band[1] for p in context)
    return (
        f"The 16K band is above zero at {above} of 6 steps. The extra gain band includes zero at {cross} of 6.",
        f"The 16K estimate reaches 0.5% at {hit} of 6 steps. Its simultaneous lower bound exceeds 0.5% at {clear} of 6.",
    )


def markdown(relative, context):
    def cell(p, pct):
        fmt = lambda x: _format(x, pct)
        lines = [f"**{fmt(p.estimate)}**"] + [
            f"[{fmt(lo)}, {fmt(hi)}]" for lo, hi in (p.ci, p.band)
        ]
        return "<br>".join(lines).replace("<0.", "&lt;0.")

    rows = [
        "### F2 versus F1 during 131K training",
        "",
        "Exploratory results from one seed and 256 shared development documents. "
        "Only 4K and 16K windows were scored. Positive values favor F2.",
        "",
        " ".join(_summary(relative, context)),
        "",
        "| Step | Relative 16K loss reduction (%) | Extra 4K to 16K gain (nats per target) |",
        "|---:|---:|---:|",
        *(
            f"| {n:,} | {cell(a, True)} | {cell(b, False)} |"
            for n, a, b in zip(STEPS, relative, context, strict=True)
        ),
        "",
        "Each cell gives the estimate, pointwise 95% interval and simultaneous 95% band in order. "
        "The relative reduction uses one minus the ratio of F2 to F1 mean loss. "
        "Extra gain subtracts F1’s 4K to 16K loss reduction from F2’s. "
        "Resampling documents within each domain 10,000 times gives a separate approximate band for each six-step family.",
    ]
    return "\n".join(rows)


def _axis(points, pct, start, end):
    """Scale all whiskers and references together, with room for end caps."""
    values = [x for p in points for x in (*p.ci, *p.band)]
    lo, hi = min(0, *values), max(1.5 * TARGET if pct else 0, *values)
    span = hi - lo
    lo, hi = lo - 0.05 * span, hi + 0.05 * span

    def x(value):
        return start + (value - lo) / (hi - lo) * (end - start)

    # Make the zero and 0.5% references independent of tick spacing.
    ticks = [0.0]
    if pct and x(TARGET) - x(0) >= 48:
        ticks.append(TARGET)
    raw = span / 4
    magnitude = 10 ** math.floor(math.log10(raw))
    unit = min(k * magnitude for k in (1, 2, 2.5, 5, 10) if k * magnitude >= raw)
    if pct:
        unit = max(TARGET / 2, unit)
    for n in range(math.ceil(lo / unit), math.floor(hi / unit) + 1):
        t = n * unit
        if all(abs(x(t) - x(v)) >= 52 for v in ticks):
            ticks.append(t)
    return x, sorted(ticks)


INK, SLATE, GREEN, OCHRE = "#172e43", "#45596d", "#086959", "#ab530e"
TITLE = "F2 versus F1 during 131K training"


def svg(relative, context):
    summary = _summary(relative, context)
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="850" height="495" viewBox="0 0 850 495" '
        'role="img" aria-labelledby="title description">',
        f'<title id="title">{TITLE}</title>',
        '<desc id="description">Six paired development checkpoints from one training seed. '
        "Positive values favor F2. Left, percent reduction in 16K loss. Right, extra loss reduction "
        "from scoring at 16K instead of 4K in nats per target. " + " ".join(summary) + "</desc>",
        '<rect width="850" height="495" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
    ]

    def text(x, y, s, size=14, color=INK, weight=400, anchor="start"):
        out.append(
            f'<text x="{x:.2f}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def line(x, y, X, Y, color, width=1, dash=False):
        stroke = ' stroke-dasharray="5 4"' if dash else ""
        out.append(
            f'<line x1="{x:.2f}" y1="{y}" x2="{X:.2f}" y2="{Y}" '
            f'stroke="{color}" stroke-width="{width}"{stroke}/>'
        )

    def whiskers(y, mean, ci, band, offset=6):
        line(ci[0], y - 5, ci[1], y - 5, GREEN, 4)
        out.append(
            f'<circle cx="{mean:.2f}" cy="{y-5}" r="5.5" fill="{GREEN}" stroke="white" stroke-width="1.5"/>'
        )
        line(band[0], y + offset, band[1], y + offset, SLATE, 1.8)
        for x in band:
            line(x, y + offset - 4, x, y + offset + 4, SLATE, 1.8)

    text(20, 31, TITLE, 22, INK, 700)
    text(830, 30, "Exploratory  ·  one training seed", 14, GREEN, 700, "end")
    text(
        20,
        55,
        "Scores use 4K and 16K windows on the same 256 development documents. Positive values favor F2.",
    )
    whiskers(80, 42, (26, 58), (20, 64), offset=11)
    text(76, 80, "Estimate and pointwise 95% interval", 13)
    text(76, 96, "Simultaneous 95% band across six steps", 13)
    line(478, 78, 518, 78, SLATE, 1.5)
    text(529, 82, "Zero difference", 13)
    line(664, 78, 704, 78, OCHRE, 2, True)
    text(715, 82, "0.5% target", 13)
    line(19, 106, 831, 106, "#b5c5ce")
    text(20, 164, "Step", 13, SLATE, 700)
    for i, n in enumerate(STEPS):
        y = 194 + 42 * i
        if not i % 2:
            out.append(f'<rect x="12" y="{y-20}" width="826" height="42" fill="#f1f5f7"/>')
        text(20, y + 5, f"{n:,}", 14, INK, 700)
    line(445, 114, 445, 425, "#c9d5dd")
    for points, pct, start, end, right, head, unit in (
        (
            relative,
            True,
            100,
            335,
            428,
            "A   Relative 16K loss reduction",
            "One minus F2 / F1 mean loss (%)",
        ),
        (
            context,
            False,
            478,
            716,
            830,
            "B   Extra benefit from 4K to 16K",
            "F2 minus F1 loss reduction (nats per target)",
        ),
    ):
        text(start - 5, 126, head, 16, INK, 700)
        text(start - 5, 145, unit, 13, SLATE)
        text(right, 164, "Estimate", 13, SLATE, 700, "end")
        x, ticks = _axis(points, pct, start, end)
        for v in ticks:
            label = f"{v*100 if pct else v:.4g}".replace("-", "−")
            text(x(v), 164, label, 13, OCHRE if pct and v == TARGET else SLATE, 400, "middle")
            if v != 0 and (not pct or v != TARGET):
                line(x(v), 174, x(v), 426, "#cfdae2")
        line(x(0), 174, x(0), 426, SLATE, 1.5)
        if pct:
            line(x(TARGET), 174, x(TARGET), 426, OCHRE, 1.8, True)
        for i, p in enumerate(points):
            y = 194 + 42 * i
            out.append("<g>")
            out.append(
                f"<title>Step {STEPS[i]:,} · {head} · pointwise 95% "
                + escape(" to ".join(_format(t, pct) for t in p.ci))
                + " · simultaneous 95% "
                + escape(" to ".join(_format(t, pct) for t in p.band))
                + "</title>"
            )
            whiskers(y, x(p.estimate), [x(t) for t in p.ci], [x(t) for t in p.band])
            text(right, y + 5, _format(p.estimate, pct), 14, INK, 700, "end")
            out.append("</g>")
    line(19, 426, 831, 426, "#b5c5ce")
    text(20, 447, summary[0], 14, INK, 700)
    text(20, 468, summary[1], 14)
    text(
        20,
        487,
        "Each metric has its own approximate simultaneous band from 10,000 paired document resamples.",
        13,
        SLATE,
    )
    return "\n".join([*out, "</g>", "</svg>"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--report", type=Path, default=HERE / "margin-11394.json")
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--format", choices=("svg", "markdown"), default="svg")
    args = parser.parse_args(argv)
    try:
        panel = verify(args.report.read_bytes(), args.sha256)
        print((svg if args.format == "svg" else markdown)(*panel))
    except (ValueError, TypeError, KeyError, OverflowError, OSError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
