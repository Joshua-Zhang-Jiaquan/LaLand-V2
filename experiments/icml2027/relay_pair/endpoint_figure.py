"""Generate the step-25,344 SVG solely from the pinned public paired summary.

Run `python -I -B endpoint_figure.py --write` here to regenerate. Use `--check` or
no arguments to verify the committed bytes. The generator uses only the standard library.
"""

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

__all__ = ["render"]
_ROOT = Path(__file__).resolve().parent / "step-25344"
_SOURCE = _ROOT / "summary.json"
_OUTPUT = _ROOT / "changes.svg"
_SOURCE_SHA256 = "5287cf457e3345f535cf11d3e62847bb363b4a8bcafd52cd0e73e7d79d77d527"
_ARMS = ("plain", "confidence", "follow", "credit")
_REFERENCES = ("contextual", "context_alternative", "calibrated")
_METRICS = ("loss", "accuracy_pp")
_ROWS = (151, 203, 255, 307)
_INK = "#142c3f"
_STROKE = "#224f70"
_MUTED = "#405667"
_TITLE = "Trained readers versus the frozen contextual reader"


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _load(raw):
    _require(sha256(raw).hexdigest() == _SOURCE_SHA256, "public summary digest changed")
    return _select(json.loads(raw)["pairs"])


def _select(panel):
    """Check both 12-pair families before displaying their four contextual contrasts."""
    _require((panel["step"], panel["documents"], panel["targets"], panel["draws"],
              panel["seed"]) == (25344, 64, 16384, 20000, 177313), "wrong endpoint or panel")
    levels = panel["readers"]
    families = panel["families"]
    _require(set(levels) == set(_ARMS + _REFERENCES) and set(families) == set(_METRICS),
             "wrong readers or metrics")
    for family in families.values():
        _require(family["size"] == 12 and isfinite(family["critical"]) and family["critical"] > 0,
                 "wrong simultaneous family")
    expected = {(a, b) for a in _ARMS for b in _REFERENCES}
    selected = {}
    for pair in panel["pairs"]:
        arm, ref = pair["arm"], pair["reference"]
        _require((arm, ref) in expected, "duplicate or unexpected pair")
        expected.remove((arm, ref))
        left, right = levels[ref], levels[arm]
        # A positive gain always favors the trained reader.
        gains = (left["nll"] - right["nll"], 100 * (right["hits"] - left["hits"]) / 16384)
        values = []
        for key, gain in zip(_METRICS, gains):
            effect = pair[key]
            mean, sd = effect["mean"], effect["sd"]
            lower, upper = effect["simultaneous"]
            _require(effect["descriptive"] is False and sd > 0
                     and all(map(isfinite, (gain, mean, sd, lower, upper)))
                     and isclose(mean, gain, abs_tol=2e-13, rel_tol=0), "wrong direction or unit")
            half = families[key]["critical"] * sd
            _require(lower < mean < upper and isclose(lower, mean - half, abs_tol=2e-13, rel_tol=0)
                     and isclose(upper, mean + half, abs_tol=2e-13, rel_tol=0)
                     and effect["simultaneous_includes_zero"] is (lower <= 0 <= upper),
                     "inconsistent simultaneous interval")
            values.append((mean, lower, upper))
        if ref == "contextual":
            selected[arm] = tuple(values)
    _require(not expected, "incomplete comparison family")
    return [selected[arm] for arm in _ARMS]


def _signed(x, digits):
    return f"{x:+.{digits}f}".replace("-", "−")


def _description(rows):
    lines = [
        "The same 64 development documents contribute 16,384 targets at step 25,344.",
        "Positive values favor the trained reader. Loss reduction is frozen minus trained "
        "negative log likelihood in nats per target. Accuracy change is trained minus frozen "
        "accuracy in percentage points.",
        "Bars give simultaneous 95% intervals from 20,000 paired document bootstrap draws. "
        "Each metric uses all 12 comparisons. Open circles mark intervals that include zero.",
    ]
    for name, row in zip(_ARMS, rows):
        values = []
        for kind, (mean, lo, hi) in zip(("Loss reduction", "accuracy change"), row):
            values.append(f"{kind} {_signed(mean, 6)} ({_signed(lo, 6)} to {_signed(hi, 6)})")
        lines.append(f"{name.title()}. {', '.join(values)}.")
    return " ".join(lines)


def _text(root, x, y, label, size=20, anchor="start", weight="normal", color=_INK):
    node = ET.SubElement(root, "text", x=str(x), y=str(y), fill=color,
                         **{"font-size": str(size), "text-anchor": anchor, "font-weight": weight})
    node.text = label


def _line(root, x1, y1, x2, y2, stroke, width, **attrs):
    ET.SubElement(root, "line", x1=f"{x1:.3f}", x2=f"{x2:.3f}", y1=str(y1), y2=str(y2),
                  stroke=stroke, **{"stroke-width": str(width)}, **attrs)


def _panel(root, rows, metric, start, end, label, limits, ticks, heading, units):
    low, high = limits

    def pos(value):
        _require(low <= value <= high, "bound outside axis")
        return start + (value - low) / (high - low) * (end - start)

    mid = (start + end) / 2
    _text(root, mid, 88, heading, 23, "middle", "bold")
    _text(root, mid, 111, units, 19, "middle", color=_MUTED)
    _text(root, label, 100, "Mean", 20, "end", "bold")
    for t in ticks:
        x = pos(t)
        if t == 0:
            _line(root, x, 125, x, 333, "#4a5a66", 2, **{"stroke-dasharray": "6 4"})
        else:
            _line(root, x, 125, x, 333, "#c4cfd6", 1)
        _line(root, x, 333, x, 340, _MUTED, 1.5)
        tick = _signed(t, 1 if metric else 2) if t else "0"
        _text(root, x, 362, tick, 19, "middle", color=_MUTED)
    _line(root, start, 333, end, 333, _MUTED, 1.5)
    for y, row in zip(_ROWS, rows):
        mean, lower, upper = row[metric]
        first, last = pos(lower), pos(upper)
        _line(root, first, y, last, y, _STROKE, 3)
        for x in (first, last):
            _line(root, x, y - 8, x, y + 8, _STROKE, 3)
        fill = "#ffffff" if lower <= 0 <= upper else _INK
        ET.SubElement(root, "circle", cx=f"{pos(mean):.3f}", cy=str(y), r="7.5", fill=fill,
                      stroke=_INK, **{"stroke-width": "3"})
        _text(root, label, y + 7, _signed(mean, 3 if metric else 4), 21, "end", "bold")


def render():
    """Return a standalone UTF-8 SVG string. Only numeric aggregate effects enter the chart."""
    rows = _load(_SOURCE.read_bytes())
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", role="img", width="1120",
                      height="452", viewBox="0 0 1120 452",
                      **{"font-family": "DejaVu Sans, sans-serif", "xml:lang": "en"})
    ET.SubElement(root, "title").text = _TITLE
    ET.SubElement(root, "desc").text = _description(rows)
    ET.SubElement(root, "rect", width="1120", height="452", fill="#ffffff")
    _text(root, 20, 39, _TITLE, 26, weight="bold")
    _text(root, 1100, 38, "Step 25,344  ·  64 documents", 20, "end", color=_MUTED)
    _line(root, 20, 56, 1100, 56, _INK, 2)
    _text(root, 20, 100, "Training arm", 20, weight="bold")
    for i, (arm, y) in enumerate(zip(_ARMS, _ROWS)):
        if i % 2:
            ET.SubElement(root, "rect", x="12", y=str(y - 26), width="1096", height="52",
                          fill="#f0f4f6")
        _text(root, 20, y + 7, arm.title(), 21, weight="bold")
    _line(root, 646, 70, 646, 363, "#acbbc5", 1.5)
    _panel(root, rows, 0, 176, 518, 623, (-.065, .008), (-.06, -.04, -.02, 0),
           "Loss reduction", "nats per target")
    _panel(root, rows, 1, 669, 1005, 1100, (-.16, 2.12), (0, .5, 1, 1.5, 2),
           "Accuracy change", "percentage points")
    _line(root, 20, 381, 1100, 381, "#acbbc5", 1.5)
    _text(root, 20, 407, "Positive values favor the trained reader. Open circles mark intervals "
          "that include zero.", 20)
    _text(root, 20, 434, "Bars show simultaneous 95% intervals across 12 paired comparisons per "
          "metric.", 20, color=_MUTED)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="regenerate the figure")
    mode.add_argument("--check", action="store_true", help="verify the figure (default)")
    args = parser.parse_args(argv)
    raw = render().encode("utf-8")
    if args.write:
        _OUTPUT.write_bytes(raw)
    _require(_OUTPUT.read_bytes() == raw, "figure differs from the pinned summary")


if __name__ == "__main__":
    main()
