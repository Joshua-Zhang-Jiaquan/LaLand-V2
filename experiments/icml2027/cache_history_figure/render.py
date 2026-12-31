"""Rebuild with --render or verify both outputs without writing."""

import argparse
import csv
import io
from hashlib import sha256
from xml.sax.saxutils import escape

from .records import HERE, check, load, records

INK, NOTE, GRID = "#132D40", "#445C6E", "#CEDDE6"
BLUE, TEAL, AMBER = "#155E91", "#00695E", "#A14412"
STARTS = (294, 774)
AXES = {
    "posterior_length": (0, 0.03, 5, 2, TEAL),
    "posterior_swap": (0, 0.03, 5, 2, BLUE),
    "over_fixed": (-0.002, 0.002, 5, 3, AMBER),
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
    kind = row["effect"]
    first, step, n, places, ink = AXES[kind]
    if row["primary"]:
        yield f'<rect x="{x-39}" y="{y-37}" width="462" height="76" rx="5" fill="#E5F5F1"/>'
    for i in range(n + 1):
        u = x + 384 * i / n
        value = first + step * i
        yield text(u, y - 19, signed(value, places), 16, NOTE, 400, "middle")
        yield line(u, y - 11, u, y + 11, NOTE if value == 0 else GRID, 2 if value == 0 else 1)
    points = [row[k] for k in ("ci95_low", "mean_nats_per_target", "ci95_high")]
    left, pos, right = [x + (v - first) * 384 / (step * n) for v in points]
    check(x < left < pos < right < x + 384, "Interval outside scale")
    low, mean, high = map(signed, points)
    key = f'{row["panel"]}_{row["arm"]}_{row["effect"]}'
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
    check(
        len(rows) == 12 and [r["primary"] for r in rows] == [True] + [False] * 11,
        "Primary row mismatch",
    )
    yield (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="938" '
        'viewBox="0 0 1220 938" role="img" aria-labelledby="title desc" '
        'font-family="Arial, Helvetica, sans-serif">'
    )
    title = "Older cache history reduced token loss"
    yield f'<title id="title">{title}</title>'
    yield (
        '<desc id="desc">Training diagnostic at step 8,954. Extending a sparse lexical cache '
        "from 16K to 65K improved paired loss on these 110 continuous records with native 16K "
        "and cued 65K neural predictions held fixed separately. Swapping the oldest cache "
        "content increased loss. Posterior gains over fixed Q remain uncertain.</desc>"
    )
    yield '<rect width="1220" height="938" fill="white"/>'
    yield text(32, 32, "TRAINING DIAGNOSTIC  ·  STEP 8,954  ·  SEED 42", 18, BLUE, 700)
    yield text(
        1186, 32, "110 continuous records scheduled for later training", 19, NOTE, 400, "end"
    )
    yield text(32, 77, title, 35, INK, 700)
    yield text(
        32,
        109,
        "Differences in nats per target. Positive estimates favor the intact 65K cache with posterior weighting.",
        20,
        NOTE,
    )
    yield from panel(
        129,
        "A",
        "Native 16K neural predictions held fixed",
        "55 reciprocal pairs  ·  28,160 targets",
        ("F2", "F1"),
    )
    yield from panel(
        471, "B", "Cued 65K neural predictions held fixed", "Same pairs and targets", ("F2", "F1")
    )
    labels = (
        ("16K → 65K cache", "Posterior gain"),
        ("Swap penalty", "Older cache only"),
        ("Gain over fixed Q", "65K cache  ·  Finer scale"),
    )
    for i, y in enumerate((252, 334, 416, 594, 676, 758)):
        title, note = labels[i % 3]
        if i % 3:
            yield line(32, y - 42, 1186, y - 42)
        yield text(32, y + 3, title, 21, INK, 600)
        yield text(
            32,
            y + 27,
            "Primary in F2" if i == 0 else note,
            17,
            TEAL if i == 0 else NOTE,
            600 if i == 0 else 400,
        )
        for x, r in zip(STARTS, rows[2 * i : 2 * i + 2], strict=True):
            yield from point(r, x, y)
    yield line(32, 811, 1186, 811, NOTE, 1.5)
    yield text(
        32,
        842,
        "Swapping the oldest 49,152 cache tokens raised loss. All four intervals against fixed Q span zero.",
        20,
        INK,
        700,
    )
    audit = "The cache offered a correct token outside the 16K crop for 1,397 targets. For 1,394 it was over 16,384 tokens away."
    yield text(32, 872, audit, 18, NOTE)
    d = rows[0]
    domain = "   ·   ".join(
        f"{name} {signed(d[key+'_mean'],4)}"
        for name, key in (("English", "en"), ("Chinese", "zh"), ("Math", "math"), ("QA", "qa"))
    )
    yield text(32, 900, "Primary gain by domain  ·  " + domain, 18, NOTE)
    yield text(
        32,
        925,
        "Fixed Q mixes neural and copy probabilities equally on a match. These training records cannot support model selection.",
        18,
        NOTE,
    )
    yield "</svg>"


def draw(rows):
    return ("\n".join(figure(rows)) + "\n").encode()


def build(write=False):
    rows = records(load())
    for ext, raw in (("csv", table(rows)), ("svg", draw(rows))):
        path = HERE / ("history." + ext)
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
