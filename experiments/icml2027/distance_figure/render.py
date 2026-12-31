"""Verify the distance figure and CSV by default. Pass --render to regenerate them."""

import argparse
import csv
from hashlib import sha256
import io
from xml.sax.saxutils import escape

from .records import HERE, check, inputs, records

INK, SUB, GRID = "#142D40", "#42596B", "#D6E0E6"
BLUE, RUST, GREEN = "#115F89", "#A24615", "#006F60"
ZERO, SCALE = 550, 7000


def tabulate(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def signed(value, decimals=5):
    return f"{value:+.{decimals}f}".replace("-", "−") if value else "0"


def text(x, y, value, size=20, color=INK, weight=400, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
    )


def line(x, y, end, bottom, ink=GRID, width=1):
    return (
        f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{end:.2f}" y2="{bottom:.2f}" '
        f'stroke="{ink}" stroke-width="{width}"/>'
    )


def panel(row, top, label):
    yield f'<rect x="18" y="{top}" width="1184" height="44" rx="4" fill="#EBF2F6"/>'
    yield text(32, top + 30, row["panel"], 23, BLUE, 700)
    yield text(69, top + 30, label, 22, INK, 700)
    unit = "rows" if row["panel"] == "A" else "members"
    sizes = (
        f'{row["units"]} {unit}  ·  {row["pairs"]} reciprocal pairs  ·  {row["targets"]:,} targets'
    )
    yield text(1187, top + 29, sizes, 19, SUB, 400, "end")


def axis(y1, y2):
    for i in range(-3, 4):
        x = ZERO + SCALE * i / 100
        yield line(x, y1, x, y2, SUB if i == 0 else GRID, 2 if i == 0 else 1)


def observation(row, y):
    kind = row["measure"]
    color = {"length": BLUE, "buffered_swap": RUST, "buffered_interaction": GREEN}[kind]
    lo, mu, hi = row["ci95_low"], row["mean_nats_per_target"], row["ci95_high"]
    left, pos, right = (ZERO + SCALE * v for v in (lo, mu, hi))
    check(300 < left < pos < right < 795, "Whisker outside shared axis")
    yield f'<g id="{row["source_key"]}">'
    yield (
        f'<title>{row["label"]} · {signed(mu,7)} '
        f"[{signed(lo,7)}, {signed(hi,7)}] nats per target</title>"
    )
    yield text(32, y + 7, row["label"], 20, INK, 600)
    yield line(left, y, right, y, color, 3)
    for x in (left, right):
        yield line(x, y - 7, x, y + 7, color, 2)
    if kind == "length":
        yield f'<circle cx="{pos:.2f}" cy="{y}" r="6.5" fill="{color}"/>'
    elif kind == "buffered_swap":
        yield f'<rect x="{pos-6:.2f}" y="{y-6}" width="12" height="12" fill="{color}"/>'
    else:
        yield f'<path d="M{pos:.2f} {y-8}l8 8 -8 8 -8 -8Z" fill="{color}"/>'
    yield text(917, y + 7, signed(mu), 21, color, 700, "end")
    yield text(1187, y + 7, f"[{signed(lo)}, {signed(hi)}]", 20, INK, 400, "end")
    yield "</g>"


def figure(rows):
    check(
        [r["panel"] for r in rows] == ["A"] * 4 + ["B"] * 3
        and all(r["ci95_low"] < 0 for r in rows[:5])
        and rows[5]["ci95_low"] < 0 < rows[5]["ci95_high"]
        and rows[6]["ci95_low"] > 0,
        "Caption disagrees with contrasts",
    )
    title = "Longer context and sensitivity to distant text"
    finding = "The linear state responded to distant text. A 65K prediction advantage over 16K remains unproven."
    yield (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="780" '
        'viewBox="0 0 1220 780" role="img" aria-labelledby="title desc" '
        'font-family="Arial, Helvetica, sans-serif">'
    )
    yield f'<title id="title">{title}</title>'
    yield (
        '<desc id="desc">Frozen F2, step 8,954. Circles show 16K minus 65K loss. '
        "The square shows the native buffered swap penalty. The diamond isolates the linear "
        f"contribution to that penalty. The two populations are separate. {finding}</desc>"
    )
    yield '<rect width="1220" height="780" fill="white"/>'
    yield text(32, 35, "FROZEN F2  ·  STEP 8,954  ·  SEED 42", 18, BLUE, 700)
    yield text(
        1187, 35, "Exploratory  ·  Separate samples  ·  No model selection", 19, SUB, 400, "end"
    )
    yield text(32, 81, title, 34, INK, 700)
    yield text(
        32,
        116,
        "Length gain = 16K loss − 65K loss in nats per target. Positive values favor 65K.",
        21,
        SUB,
    )
    yield from panel(rows[0], 139, "Packed development rows")
    yield text(32, 213, "Length gain", 18, SUB, 700)
    yield text(917, 213, "Mean", 18, SUB, 700, "end")
    yield text(1187, 213, "Paired 95% interval", 18, SUB, 700, "end")
    for i in range(-3, 4):
        yield text(ZERO + i * 70, 213, signed(i / 100, 2), 17, SUB, 400, "middle")
    yield line(32, 225, 1187, 225)
    yield from axis(225, 385)
    for i, row in enumerate(rows[:4]):
        yield from observation(row, 245 + 40 * i)
    yield from panel(rows[4], 397, "Future training members before exposure")
    yield from axis(453, 579)
    for i, row in enumerate(rows[4:]):
        yield from observation(row, 474 + 42 * i)
    yield line(32, 589, 1187, 589, SUB, 1.5)
    yield text(
        32,
        621,
        "Buffered swap penalty = swapped loss − original loss at 65K. "
        "Positive values favor the original prefix.",
        20,
        SUB,
    )
    yield text(
        32,
        654,
        "Linear effect = penalty with the linear read on − penalty with it off. "
        "Local addresses fixed, direct copying off.",
        19,
        SUB,
    )
    yield text(
        32,
        687,
        "The unbuffered control failed in 1 of 880 blocks. Both swaps shown keep 256 extra tokens fixed. "
        "Failures fell to 0.",
        19,
        SUB,
    )
    yield line(32, 707, 1187, 707)
    yield text(32, 739, finding, 20, INK, 700)
    yield text(
        32,
        766,
        "Bars use 10,000 paired draws within domains. "
        "The equal-weight mixture was the primary contrast in A.",
        18,
        SUB,
    )
    yield "</svg>"


def draw(rows):
    return ("\n".join(figure(rows)) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    write = parser.parse_args().render
    rows = records(*inputs())
    for extension, raw in (("svg", draw(rows)), ("csv", tabulate(rows))):
        path = HERE / ("distance-8954." + extension)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise SystemExit(f"Unsafe output path for {path.name}")
        if write:
            path.unlink(missing_ok=True)
            with path.open("xb") as f:
                f.write(raw)
        if not path.is_file() or path.read_bytes() != raw:
            raise SystemExit(f"Rebuild {path.name} with --render")
        print(sha256(raw).hexdigest(), path.name)


if __name__ == "__main__":
    main()
