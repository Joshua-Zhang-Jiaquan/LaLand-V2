"""Check the paired comparison figure. Use --render to rebuild the SVG and CSV."""

import argparse
import csv
import io
from hashlib import sha256
from xml.sax.saxutils import escape

from .records import HERE, LABELS, check, inputs, records

INK, NOTE, GRID = "#112C40", "#41596D", "#D6E2E9"
BLUE, TEAL = "#165A91", "#006C60"
STARTS = (294, 772)


def table(rows):
    file = io.StringIO(newline="")
    writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return file.getvalue().encode()


def signed(x, precision):
    return f"{x:+.{precision}f}".replace("-", "−") if x else "0"


def text(x, y, value, size=20, color=INK, weight=400, align="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
        f'text-anchor="{align}" fill="{color}">{escape(value)}</text>'
    )


def line(x, y, right, bottom, color=GRID, width=1):
    return (
        f'<line x1="{x:.3f}" x2="{right:.3f}" y1="{y}" y2="{bottom}" '
        f'stroke="{color}" stroke-width="{width}"/>'
    )


def axes(index, title, units, ink, bg, top, levels):
    yield f'<rect x="18" y="{top}" width="1164" height="44" rx="5" fill="{bg}"/>'
    yield text(32, top + 30, index, 23, ink, 700)
    yield text(69, top + 30, title, 22, INK, 700)
    yield text(1166, top + 29, units, 20, ink, 700, "end")
    yield text(32, top + 78, "Mean [paired 95% CI]", 18, NOTE, 600)
    for col, x0 in enumerate(STARTS):
        label = "65K − 16K  ·  Paired change" if col else "At 65K"
        yield text(x0 + 190, top + 78, label, 20, INK, 600, "middle")
        for i in range(-1, 4):
            x = x0 + 95 * (i + 1)
            value = signed(i / 100, 2) if index == "A" else signed(i * 200, 0)
            yield text(x, top + 107, value, 17, NOTE, 400, "middle")
            for y in levels:
                yield line(x, y - 15, x, y + 12, NOTE if i == 0 else GRID, 2 if i == 0 else 1)


def mark(row, x0, y):
    name = row["effect"]
    gap = name == "gap"
    ink = BLUE if gap else TEAL
    factor = row["display_units_per_nat"]
    values = [
        row[key] * factor for key in ("ci95_low_nats", "mean_nats_per_target", "ci95_high_nats")
    ]
    left, pos, right = [x0 + 95 * (1 + v / (0.01 if gap else 200)) for v in values]
    check(x0 < left < pos < right < x0 + 380, "Point or interval outside the panel")
    lo, mean, hi = [signed(v, 5 if gap else 2) for v in values]
    yield f'<g id="{name}_{row["contrast"]}">'
    yield f'<title>{LABELS[name]} · {row["contrast"].replace("_"," ")} · {mean} [{lo}, {hi}]</title>'
    yield line(left, y, right, y, ink, 3)
    for edge in (left, right):
        yield line(edge, y - 7, edge, y + 7, ink, 2)
    # A short vertical tick preserves the subpixel interval of the pointer change.
    if name == "pointer":
        yield line(pos, y - 10, pos, y + 10, ink, 2)
    else:
        yield f'<circle cx="{pos:.3f}" cy="{y}" r="6.5" fill="{ink}"/>'
    caption = f'<tspan font-weight="700" fill="{ink}">{mean}</tspan>  [{lo}, {hi}]'
    yield (
        f'<text x="{x0+190}" y="{y+30}" font-size="20" fill="{INK}" '
        f'text-anchor="middle">{caption}</text>'
    )
    yield "</g>"


def figure(rows):
    yield (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="804" '
        'viewBox="0 0 1200 804" role="img" aria-labelledby="title desc" '
        'font-family="Arial, Helvetica, sans-serif">'
    )
    title = "What changes with a second read at 65K?"
    yield f'<title id="title">{title}</title>'
    yield (
        '<desc id="desc">On 110 future training records, separately trained F2 scores '
        "better than F1 at 65K. The interval for enabling the second read in frozen F2 "
        "crosses zero. Panel A uses nats and panel B uses millionths of a nat per target. "
        "The second column subtracts each 16K estimate from its paired 65K estimate.</desc>"
    )
    yield '<rect width="1200" height="804" fill="white"/>'
    yield text(32, 32, "STEP 8,954  ·  SEED 42", 18, BLUE, 700)
    yield text(
        1166,
        32,
        "110 future training records  ·  55 pairs  ·  28,160 matched targets",
        19,
        NOTE,
        400,
        "end",
    )
    yield text(32, 75, title, 35, INK, 700)
    yield text(
        32,
        109,
        "Positive loss reductions favor F2 in A and enabling the second read in B. The panels use different scales.",
        20,
        NOTE,
    )
    levels = (265, 453, 523, 593, 663)
    yield from axes(
        "A", "Separately trained models", "Nats per target", BLUE, "#EAF2F9", 130, levels[:1]
    )
    yield from axes(
        "B",
        "Second read in frozen F2",
        "Millionths of a nat per target",
        TEAL,
        "#E5F4F0",
        318,
        levels[1:],
    )
    for i, y in enumerate(levels):
        pair = rows[i * 2 : i * 2 + 2]
        name = pair[0]["effect"]
        if i > 1:
            yield line(32, y - 27, 1166, y - 27, GRID)
        yield text(32, y + 8, LABELS[name], 21, INK, 700 if i < 2 else 500)
        if name == "linear":
            yield text(32, y + 30, "Primary comparison", 16, TEAL, 600)
        for x0, row in zip(STARTS, pair, strict=True):
            yield from mark(row, x0, y)
    yield line(32, 711, 1166, 711, NOTE, 1.5)
    est = rows[2]["mean_nats_per_target"]
    yield text(
        32,
        742,
        f"At 65K, the second read’s estimated gain is {signed(est,6)} nats per target. Its interval crosses zero.",
        20,
        INK,
        700,
    )
    yield text(
        32,
        770,
        "The gap between runs cannot isolate the second read. Shares average the marginal gain over all six orders.",
        19,
        NOTE,
    )
    yield text(
        32,
        795,
        "Intervals use 10,000 draws of whole pairs within domain. These training records serve only as a diagnostic.",
        18,
        NOTE,
    )
    yield "</svg>"


def draw(rows):
    return ("\n".join(figure(rows)) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    write = parser.parse_args().render
    rows = records(*inputs())
    for ext, raw in (("svg", draw(rows)), ("csv", table(rows))):
        path = HERE / ("second-8954." + ext)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise SystemExit(f"Unsafe output path for {path.name}")
        if write:
            path.unlink(missing_ok=True)
            with path.open("xb") as f:
                f.write(raw)
        if not path.is_file() or path.read_bytes() != raw:
            raise SystemExit(f"Regenerate {path.name} with --render")
        print(sha256(raw).hexdigest(), path.name)


if __name__ == "__main__":
    main()
