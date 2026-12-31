"""Rebuild with --render or verify both outputs without writing."""

import argparse
import csv
import io
from hashlib import sha256
from xml.sax.saxutils import escape

from .records import HERE, check, inputs, records

INK, NOTE, GRID = "#132D40", "#445C6E", "#CEDDE6"
BLUE, TEAL, AMBER = "#155E91", "#00695E", "#A14412"
STARTS = (294, 774)
# The same comparison always has the same axis, including across checkpoints.
AXES = {
    "base": (0, 0.1, 5, 1, BLUE),
    "width": (-0.03, 0.03, 5, 2, TEAL),
    "fixed": (-0.002, 0.002, 3, 3, AMBER),
}


def table(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def signed(x, n=5):
    return f"{x:+.{n}f}".replace("-", "−") if x else "0"


def text(x, y, label, size=20, ink=INK, weight=400, align="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{ink}" '
        f'font-weight="{weight}" text-anchor="{align}">{escape(label)}</text>'
    )


def line(x, y, end, bottom, ink=GRID, width=1):
    return (
        f'<line x1="{x:.3f}" y1="{y}" x2="{end:.3f}" y2="{bottom}" '
        f'stroke="{ink}" stroke-width="{width}"/>'
    )


def panel(top, letter, title, details, columns):
    yield f'<rect x="18" y="{top}" width="1184" height="44" rx="5" fill="#EAF1F6"/>'
    yield text(32, top + 30, letter, 23, BLUE, 700)
    yield text(68, top + 30, title, 22, INK, 700)
    yield text(1186, top + 29, details, 19, NOTE, 400, "end")
    yield text(32, top + 76, "Mean [paired 95% CI]", 18, NOTE, 600)
    for x, name in zip(STARTS, columns, strict=True):
        yield text(x + 192, top + 76, name, 21, INK, 700, "middle")


def point(row, x, y):
    kind = row["comparison"]
    first, step, n, places, ink = AXES[kind]
    for i in range(n + 1):
        u = x + 384 * i / n
        value = first + step * i
        yield text(u, y - 19, signed(value, places), 16, NOTE, 400, "middle")
        yield line(u, y - 11, u, y + 11, NOTE if value == 0 else GRID, 2 if value == 0 else 1)
    points = [row[k] for k in ("ci95_low", "mean_nats_per_target", "ci95_high")]
    left, pos, right = [x + (v - first) * 384 / (step * n) for v in points]
    check(x < left < pos < right < x + 384, "Interval outside scale")
    low, mean, high = map(signed, points)
    key = f'{row["panel"]}_{row["arm"]}_{row["source_key"]}'
    yield f'<g id="{key}">'
    yield (
        f'<title>{row["arm"]} · {row["reference"]} − {row["alternative"]} · '
        f"{mean} [{low}, {high}] nats per target</title>"
    )
    yield line(left, y, right, y, ink, 3)
    for edge in (left, right):
        yield line(edge, y - 7, edge, y + 7, ink, 2)
    yield f'<circle cx="{pos:.3f}" cy="{y}" r="6.5" fill="{ink}"/>'
    yield (
        f'<text x="{x+192}" y="{y+30}" font-size="20" fill="{INK}" text-anchor="middle">'
        f'<tspan font-weight="700" fill="{ink}">{mean}</tspan> [{low}, {high}]</text>'
    )
    yield "</g>"


def figure(rows):
    yield (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="820" '
        'viewBox="0 0 1220 820" role="img" aria-labelledby="title desc" '
        'font-family="Arial, Helvetica, sans-serif">'
    )
    title = "How much does copying reduce loss?"
    yield f'<title id="title">{title}</title>'
    yield (
        '<desc id="desc">Both readers gain from 16K instead of 4K cache history on 236 '
        "development documents. The posterior has no clear advantage over fixed Q. On 40 "
        "separate packed rows the gain from extending the cache to 65K remains uncertain. "
        "All neural predictions use 16K. The three comparisons use different axes.</desc>"
    )
    yield '<rect width="1220" height="820" fill="white"/>'
    yield text(32, 46, title, 34, INK, 700)
    yield text(1186, 44, "Reused development text", 18, NOTE, 600, "end")
    yield text(
        32,
        80,
        "Neural base P stays at 16K. Positive values mean lower loss in nats per target. Scales vary by comparison.",
        20,
        NOTE,
    )
    yield from panel(
        102,
        "A",
        "236 documents across four domains",
        "Step 8,834  ·  60,416 targets",
        ("F2  ·  Posterior, 16K cache", "F1  ·  Posterior, 16K cache"),
    )
    yield from panel(
        446,
        "B",
        "40 packed rows in two languages",
        "Step 8,954  ·  20 pairs  ·  10,240 targets",
        ("F2  ·  Posterior, 65K cache", "F2  ·  Fixed Q, 65K cache"),
    )
    for i, (y, name) in enumerate(
        (
            (228, "Gain over base P"),
            (310, "4K → 16K cache"),
            (392, "Gain over fixed Q"),
            (572, "Gain over base P"),
            (654, "16K → 65K cache"),
        )
    ):
        if i not in (0, 3):
            yield line(32, y - 42, 1186, y - 42)
        yield text(32, y + 7, name, 21, INK, 600)
        for x, r in zip(STARTS, rows[i * 2 : i * 2 + 2], strict=True):
            yield from point(r, x, y)
    yield line(32, 704, 1186, 704, NOTE, 1.5)
    yield text(
        32,
        735,
        "Both readers gain from 4K to 16K in A. The 16K to 65K change in B remains inconclusive.",
        21,
        INK,
        700,
    )
    yield text(
        32,
        765,
        "Fixed Q mixes P equally with copied continuations on a match. The posterior updates the weights of P and Q.",
        19,
        NOTE,
    )
    yield text(
        32,
        793,
        "Both intervals against fixed Q span zero in A. These results leave the value of a neural loop unresolved.",
        19,
        NOTE,
    )
    yield "</svg>"


def draw(rows):
    return ("\n".join(figure(rows)) + "\n").encode()


def build(write=False):
    rows = records(*inputs())
    for ext, raw in (("csv", table(rows)), ("svg", draw(rows))):
        path = HERE / ("cache." + ext)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Unsafe output path for {path.name}")
        if write:
            path.unlink(missing_ok=True)
            with path.open("xb") as f:
                f.write(raw)
        if not path.is_file() or path.read_bytes() != raw:
            raise ValueError(f"Regenerate {path.name} with --render")
        print(sha256(raw).hexdigest(), path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    build(parser.parse_args().render)
