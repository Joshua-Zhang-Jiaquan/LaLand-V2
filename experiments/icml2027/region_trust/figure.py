"""Draw the two opening comparisons from verified public region-trust reports."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

from . import verify

__all__ = ("render",)
_PANELS = (("ordinary", "Ordinary 16K"), ("packed", "Packed 524K"))
_CONTROLS = (("recent", "Recent-only lookup"), ("exchange_region", "Exchanged opening"))
_INK, _MUTED = "#142e40", "#42586a"
_BLUE, _RUST = "#105d87", "#a33f12"
_MONO = "DejaVu Sans Mono, Consolas, monospace"


def _x(value):
    """Use one linear axis for both panels. Never clip a confidence limit."""
    if not -.25 <= value <= .45:
        raise ValueError("effect outside the shared axis")
    return round(415 + 700 * value, 3)


def _signed(value):
    if value == 0.:
        return "0.0000"
    # Keep the sign of a small effect visible alongside the zero reference.
    if abs(value) >= .00005:
        label = f"{value:+.4f}"
    else:
        precision = 1 if abs(value) >= 1.e-99 else 0
        label = f"{value:+.{precision}e}".replace("e-0", "e-")
    return label.replace("-", "−")


def _text(x, y, content, size=19, *, anchor="start", color=_INK, bold=False, mono=False):
    weight = ' font-weight="bold"' if bold else ""
    font = f' font-family="{_MONO}"' if mono else ""
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}"{weight}{font}>{escape(content)}</text>')


def _line(x1, y1, x2, y2, color, width=1):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def _band(lo, hi, y):
    return [_line(lo, y, hi, y, _BLUE, 3.5),
            _line(lo, y-9, lo, y+9, _BLUE, 2.5),
            _line(hi, y-9, hi, y+9, _BLUE, 2.5)]


def _mean(x, y):
    return f'<circle cx="{x}" cy="{y}" r="7" fill="{_BLUE}" stroke="white" stroke-width="1.5"/>'


def _trim(x, y):
    return (f'<polygon points="{x},{y-7} {x+7},{y} {x},{y+7} {x-7},{y}" '
            f'fill="white" stroke="{_RUST}" stroke-width="3"/>')


def _row(panel, key, label, effect, y):
    lo, hi = effect["band"]
    mean, trimmed = effect["mean"], effect["trimmed"]
    lower, upper = _signed(lo), _signed(hi)
    # Offset the diamond vertically so coincident estimates stay distinguishable.
    return [
        f'<g id="{panel}-{key}">',
        _text(28, y+7, label, 20),
        *_band(_x(lo), _x(hi), y-8),
        _mean(_x(mean), y-8),
        _trim(_x(trimmed), y+12),
        _text(783, y+7, _signed(mean), 20, anchor="middle", color=_BLUE, mono=True),
        _text(949, y+7, f"[{lower}, {upper}]", 19, anchor="middle", mono=True),
        _text(1127, y+7, _signed(trimmed), 20, anchor="middle", color=_RUST, mono=True),
        "</g>",
    ]


def render(ordinary, packed):
    """Return accessible SVG for the prespecified distance effects, with a final newline."""
    results = (ordinary, packed)
    for (panel, _), result in zip(_PANELS, results, strict=True):
        verify.validate(result)
        if result["source"]["panel"] != panel:
            raise ValueError(f"expected {panel} panel")

    title = "How the opening affects prediction loss"
    subtitle = ("Positive gains favor the region reader with the original opening. "
                "Both panels use the same 4K neural window.")
    note = ("Bands are simultaneous within each panel. Trimmed means omit up to three "
            "pairs with the largest positive gains.")
    description = [subtitle, "Gain is comparator loss minus intact region loss in nats per token.", note]
    body = [
        '<rect width="1200" height="582" fill="white"/>',
        _text(26, 42, title, 32, bold=True),
        _text(28, 76, subtitle, 19, color=_MUTED),
        _line(24, 95, 1176, 95, "#b6c6d0", 1.5),
        _text(28, 126, "Comparator", 18, bold=True),
        _text(485, 126, "Gain in nats per token", 18, anchor="middle", bold=True),
        _mean(748, 120),
        _text(763, 126, "Mean", 18, bold=True, color=_BLUE),
        *_band(844, 870, 120),
        _text(882, 126, "97.5% joint band", 18, bold=True),
        _trim(1077, 120),
        _text(1092, 126, "Trimmed", 18, bold=True, color=_RUST),
    ]
    for i, ((panel, label), result) in enumerate(zip(_PANELS, results, strict=True)):
        top = 144 + i * 174
        pairs = result["source"]["pairs"]
        description.append(f"{label}, {pairs} reciprocal pairs.")
        body.extend([
            f'<g id="{panel}">',
            f'<rect x="24" y="{top}" width="1152" height="36" fill="#e8eff4"/>',
            _text(35, top+25, label, 20, bold=True),
            _text(1164, top+25, f"{pairs} reciprocal pairs", 18, anchor="end", color=_MUTED),
            _line(24, top+105, 1176, top+105, "#dae3ea"),
        ])
        for tick in range(-2, 5):
            x = _x(tick / 10)
            body.append(_line(x, top+36, x, top+174, "#c9d6e0" if tick else _MUTED, 1.4 if tick else 2.5))
        for j, (key, control) in enumerate(_CONTROLS):
            effect = result["comparison"]["effects"][key]
            lo, hi = effect["band"]
            removed = effect["removed"]
            description.append(
                f'{control} mean {_signed(effect["mean"])}, 97.5% simultaneous band '
                f'{_signed(lo)} to {_signed(hi)}, trimmed mean {_signed(effect["trimmed"])} '
                f'after removing {removed} {"pair" if removed == 1 else "pairs"}.')
            body.extend(_row(panel, key, control, effect, top+70+j*69))
        body.append("</g>")

    body.append(_line(240, 492, 730, 492, "#8499a8", 1.5))
    for tick in range(-2, 5):
        label = f"{tick/10:+.1f}".replace("-", "−") if tick else "0"
        body.append(_text(_x(tick / 10), 517, label, 18, anchor="middle", bold=not tick))
    body.extend([_line(24, 535, 1176, 535, "#b6c6d0", 1.5),
                 _text(28, 563, note, 18, color=_MUTED)])
    return "\n".join([
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="582" viewBox="0 0 1200 582"',
        '     role="img" aria-labelledby="title" aria-describedby="description" lang="en" xml:lang="en"',
        '     font-family="DejaVu Sans, Arial, sans-serif">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="description">{escape(" ".join(description))}</desc>',
        *body,
        "</svg>", "",
    ])


def main():
    directory = Path(__file__).resolve().parent
    results = [json.loads((directory / f"{panel}.json").read_text(encoding="utf-8"))
               for panel, _ in _PANELS]
    print(render(*results), end="")


if __name__ == "__main__":
    main()
