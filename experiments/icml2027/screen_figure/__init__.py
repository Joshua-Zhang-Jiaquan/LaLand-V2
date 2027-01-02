"""Self-contained Relay9 figures from the aggregate trajectory CSV."""

import csv
import io
import math
import re
from html import escape

__all__ = ["svg", "html"]

_ARMS = ("plain", "confidence", "follow", "credit")
_COLORS = ("#176397", "#a53c17", "#007560", "#734798", "#865809", "#9d3461")
_LEVELS = ("native", "initial", "final", "assigned", "available", "native_top", "initial_top", "final_top")
_GAINS = ("native_vs_final_loss", "initial_vs_final_loss",
          "native_vs_final_accuracy_pp", "initial_vs_final_accuracy_pp")
_MEASURES = _LEVELS + _GAINS
_MODES = ("Loss gains", "Top-one gains", "Loss levels", "Top-one levels")
_INK = "#162b39"
_MUTED = "#465c69"
_LEFT, _RIGHT = 76, 926


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _parse(text):
    if not isinstance(text, str):
        raise TypeError("pass the CSV text from matched_screen.trajectory_csv")
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    fields = reader.fieldnames or []
    _check(len(fields) == len(set(fields)) and {"arm", "step", *_MEASURES} <= set(fields),
           "missing or duplicate columns")
    panels = {}
    for row in reader:
        _check(None not in row and None not in row.values(), "incomplete trajectory row")
        name = row["arm"]
        _check(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,15}", name), "invalid arm name")
        _check(row["step"].isascii() and row["step"].isdecimal(), "invalid step")
        step = int(row["step"])
        arm = panels.setdefault(name, {})
        _check(len(panels) <= 6 and step <= 38400 and step not in arm, "unexpected arm or checkpoint")
        r = {k: float(row[k]) for k in _MEASURES}
        _check(all(map(math.isfinite, r.values())) and min(r[k] for k in _LEVELS) >= 0
               and max(r[k] for k in _LEVELS[3:]) <= 1, "invalid loss or fraction")
        for key in ("native", "initial"):
            _check(math.isclose(r[key] - r["final"], r[key + "_vs_final_loss"], abs_tol=1e-11)
                   and math.isclose(100 * (r["final_top"] - r[key + "_top"]),
                                    r[key + "_vs_final_accuracy_pp"], abs_tol=1e-11),
                   "gain disagrees with levels")
        arm[step] = r
    _check(4 <= len(panels) <= 6, "expected four to six arms")
    names = sorted(panels, key=lambda k: (_ARMS.index(k) if k in _ARMS else len(_ARMS), k))
    end = max(panels[names[0]])
    steps = [0, 16, 64, *range(256, end + 1, 256)]
    _check(end >= 256 and all(sorted(a) == steps for a in panels.values()), "unmatched checkpoints")
    return steps, {name: [panels[name][s] for s in steps] for name in names}


def _number(value, signed=False):
    if not value:
        return "0"
    if abs(value) < 1e-4 or abs(value) >= 1e4:
        s = f"{value:.2e}"
    else:
        s = f"{value:.5f}".rstrip("0").rstrip(".")
    return (("+" if signed and value > 0 else "") + s).replace("-", "−")


def _scale(values, gain):
    lo, hi = min(values), max(values)
    if gain:
        lo, hi = min(lo, 0.), max(hi, 0.)
    if hi == lo or (not gain and hi - lo < 1e-4 * max(abs(hi), abs(lo))):
        gap = max(abs(lo) * .05, .01)
        lo, hi = lo - gap, hi + gap
    span = hi - lo
    _check(math.isfinite(span) and span > 0, "unplottable range")
    unit = 10. ** max(-300, math.floor(math.log10(span) - math.log10(4)))
    step = next(k * unit for k in (1, 2, 2.5, 5, 10) if k * unit >= span / 4)
    bottom, top = lo - .085 * span, hi + .085 * span
    _check(math.isfinite(bottom) and math.isfinite(top) and top > bottom, "unplottable scale")
    ticks = [i * step for i in range(math.ceil(bottom / step), math.floor(top / step) + 1)
             if gain or i >= 0]
    return bottom, top, ticks


def _text(x, y, text, size=13, anchor="start", fill=_INK, weight=400):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}">{escape(text)}</text>')


def _line(x, y, x2, y2, zero=False):
    style = 'stroke="#728994" stroke-dasharray="4 3" class="zero"' if zero else 'stroke="#dce3e7"'
    return f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" {style}/>'


def _dot(x, y, r, color):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>'


def _chart(data, mode):
    steps, panels = data
    gain, accuracy = mode < 2, mode % 2
    if gain:
        titles = ("Both reads versus native", "Second read versus first")
        keys = _GAINS[2:] if accuracy else _GAINS[:2]
        formulas = (("Final − native", "Final − initial") if accuracy
                    else ("Native − final", "Initial − final"))
        unit = "percentage points" if accuracy else "nats per target"
        note = "Positive values mean higher accuracy" if accuracy else "Positive values mean lower loss"
    else:
        titles = ("Native", "First read", "Second read")
        keys = _LEVELS[5:] if accuracy else _LEVELS[:3]
        formulas = ("Top-one accuracy" if accuracy else "Negative log likelihood",) * 3
        unit = "percent" if accuracy else "nats per target"
        note = "Higher is better" if accuracy else "Lower is better"
    series = [[[row[key] * (100 if accuracy and not gain else 1) for row in rows]
               for rows in panels.values()] for key in keys]
    common = [v for panel in series for arm in panel for v in arm]
    height = 90 + 266 * len(keys) + 50
    title = ("Loss gains across training", "Top-one gains across training",
             "Prediction loss across training", "Top-one accuracy across training")[mode]
    legend = f"{len(steps)} checkpoints through step {steps[-1]:,}   ·   {note}   ·   Labels show the last step"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 950 {height}" '
           f'width="950" height="{height}" role="img" aria-labelledby="title{mode}" aria-describedby="desc{mode}" '
           'font-family="DejaVu Sans, Arial, sans-serif">',
           f'<title id="title{mode}">{title}</title>',
           f'<desc id="desc{mode}">{legend}. Arms in order are {", ".join(panels)}. '
           'Steps are evenly spaced by checkpoint order. Each row shares a vertical scale.</desc>',
           f'<rect width="950" height="{height}" fill="#fff"/>',
           _text(24, 36, title, 25, weight=700),
           _text(_RIGHT, 34, "RELAY9   /   DEVELOPMENT", 12, "end", _MUTED, 700),
           _text(24, 62, legend, 14, fill=_MUTED)]
    gap = 20
    width = (_RIGHT - _LEFT + gap) / len(panels) - gap
    for j, panel in enumerate(series):
        base = 90 + 266 * j
        lower, upper, ticks = _scale([v for row in panel for v in row] if gain else common, gain)

        if accuracy and not gain:
            ticks = [v for v in ticks if v <= 100]

        def y(v):
            return base + 222 - 140 * ((v - lower) / (upper - lower))

        out.extend(['<g class="panel">', _line(24, base - 9, _RIGHT, base - 9),
                    _text(24, base + 15, titles[j], 18, weight=700),
                    _text(_RIGHT, base + 14, formulas[j] + "   ·   " + unit, 13, "end", _MUTED)])
        for v in ticks:
            label = f"{v:.5g}".replace("-", "−")
            if len(label) > 8:
                label = f"{v:.1e}".replace("-", "−")
            out.append(_text(_LEFT - 9, y(v) + 4, label, 11 if len(label) > 7 else 12, "end", _MUTED))
        for i, (name, values) in enumerate(zip(panels, panel)):
            x0 = _LEFT + i * (width + gap)
            color = _COLORS[i]
            points = [(x0 + width * t / (len(values) - 1), y(v)) for t, v in enumerate(values)]
            last = _number(values[-1], signed=gain)
            label = name.title() if name in _ARMS else name
            size = min(14, int(width / (.82 * len(label))))
            out.extend([f'<g class="arm"><title>{escape(label)}, step {steps[-1]:,}, {last}</title>',
                        _text(x0 + width/2, base + 43, label, size, "middle", color, 700),
                        _text(x0 + width/2, base + 65, last, 17, "middle", _INK, 700)])
            for v in ticks:
                out.append(_line(x0, y(v), x0 + width, y(v), zero=gain and v == 0))
            path = " ".join(f"{px:.2f},{py:.2f}" for px, py in points)
            out.append(f'<polyline points="{path}" fill="none" stroke="{color}" '
                       f'stroke-width="{1.45 if len(points) > 70 else 2.1}" stroke-linejoin="round"/>')
            if len(points) <= 20:
                out.extend(_dot(px, py, 2.4, color) for px, py in points[:-1])
            out.append(_dot(*points[-1], 3.6, color))
            indices = [0, len(points)-1]
            if width > 155:
                indices.insert(1, len(points)//2)
            for idx in indices:
                px, _ = points[idx]
                anchor = "start" if idx == 0 else "end" if idx == len(points)-1 else "middle"
                out.append(_text(px, base + 243, f"{steps[idx]:,}", 12, anchor, _MUTED))
            out.append("</g>")
        out.append("</g>")
    out.extend([_line(24, height - 51, _RIGHT, height - 51),
                _text(24, height - 29, "Training steps are spaced by checkpoint order. "
                      + ("Dashed lines mark zero gain." if gain else "All rows use the same scale."),
                      12, fill=_MUTED),
                _text(24, height - 10, "Exploratory development screen   ·   Reused documents   ·   "
                      "One training seed   ·   No uncertainty bands", 12, fill=_MUTED),
                "</svg>"])
    return "\n".join(out) + "\n"


def svg(csv_text):
    """Two stacked loss-gain panels for direct use on GitHub."""
    return _chart(_parse(csv_text), 0)


def html(csv_text):
    """Four switchable metric views and per-arm tables, using only native browser controls."""
    data = _parse(csv_text)
    steps, panels = data
    css = """
body{font:16px/1.45 system-ui,sans-serif;color:#162b39;margin:1rem auto;max-width:1000px}
main{padding:0 1rem}h1{font-size:1.5rem}h2{font-size:1.15rem}
fieldset{border:0;padding:0;margin:0;min-width:0}
legend,summary{font-weight:600}legend{padding:.5rem 0}summary,label{cursor:pointer}
input{accent-color:#176397}label{margin-right:1rem;display:inline-block}
input:checked+label{color:#155a88;font-weight:650}
input:focus-visible+label,summary:focus-visible,.scroll:focus-visible{outline:3px solid #176397}
.scroll{overflow:auto}.view{display:none;margin-top:1rem}
svg{display:block;width:100%;min-width:820px;height:auto}
details{margin:.6rem 0;padding:.6rem;border:1px solid #ccd8df;border-radius:.35rem}
table{border-collapse:collapse;font-size:.85rem;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;white-space:nowrap;padding:.4rem .6rem;border-bottom:1px solid #dce3e7}
thead th{position:sticky;top:0;background:#eef3f6}
details .scroll{max-height:26rem}
"""
    css += "\n".join(f"#m{i}:checked~.views #v{i}{{display:block}}" for i in range(len(_MODES)))
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>Relay9 development trajectories</title>', f'<style>{css}</style>',
           '</head><body><main><h1>Relay9 development trajectories</h1>',
           '<fieldset><legend>Choose a measure</legend>']
    for i, name in enumerate(_MODES):
        checked = " checked" if i == 0 else ""
        out.append(f'<input type="radio" name="measure" id="m{i}" aria-controls="v{i}"{checked}>'
                   f'<label for="m{i}">{name}</label>')
    out.append('<div class="views">')
    for i, name in enumerate(_MODES):
        out.append(f'<div id="v{i}" class="scroll view" tabindex="0" role="region" '
                   f'aria-label="{name}">{_chart(data, i)}</div>')
    out.extend(['</div></fieldset><h2>Values by arm and training step</h2>',
                '<p>Losses are nats per target. “Both” compares the final read with native. '
                '“Second” compares the final read with the first. Accuracy, assigned mass and '
                'availability are percentages.</p>'])
    columns = ("Step", "Native", "First", "Final", "Both gain", "Second gain", "Native %",
               "First %", "Final %", "Assigned %", "Available %")
    for name, rows in panels.items():
        label = escape(name.title() if name in _ARMS else name)
        out.extend([f'<details><summary>{label}</summary>',
                    f'<div class="scroll" role="region" aria-label="{label} values" tabindex="0">',
                    f'<table aria-label="{label}"><thead><tr>',
                    *(f'<th scope="col">{col}</th>' for col in columns),
                    '</tr></thead><tbody>'])
        for step, row in zip(steps, rows):
            nums = [row[k] for k in (*_LEVELS[:3], *_GAINS[:2])]
            nums.extend(100 * row[k] for k in (*_LEVELS[5:], *_LEVELS[3:5]))
            cells = "".join(f"<td>{_number(v)}</td>" for v in nums)
            out.append(f'<tr><th scope="row">{step:,}</th>{cells}</tr>')
        out.append('</tbody></table></div></details>')
    out.append('</main></body></html>')
    return "\n".join(out) + "\n"
