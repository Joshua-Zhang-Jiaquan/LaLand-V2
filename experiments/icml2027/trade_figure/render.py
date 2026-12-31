"""Verify the aggregate chart and CSV by default. Regenerate with --render."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
from xml.sax.saxutils import escape

from .proof import EDGES, HERE, PATHS, PINS, inputs, require, verify

INK, NOTE, GRID = "#132D40", "#42596B", "#D3DEE4"
TOTAL, CONTEXT, QUERY = "#214968", "#006F61", "#AC4913"
STARTS = (322, 833)
SPAN = 390


def rows(reports):
    verify(reports)
    out = []
    for path, keys in {"overall": ("regret",), **PATHS}.items():
        for order, key in enumerate(keys, 1):
            after, before = EDGES[key]
            for name in PINS:
                r = reports[name]
                losses = r["results"]["loss"]["all"]
                obs = r["results"]["effect"]["all"][key]
                lo, hi = obs["ci95"]
                require(
                    lo < 0 < hi if name == "train" or key.startswith("second_") else hi < 0,
                    "figure interpretation conflicts with bounds",
                )
                out.append(
                    dict(
                        panel=name,
                        step=8954,
                        arm="F2",
                        seed=42,
                        records=r["pairs"] * 2,
                        pairs=r["pairs"],
                        targets=r["targets"],
                        draws=r["draws"],
                        path=path,
                        order=order if path != "overall" else 0,
                        effect=key,
                        from_cell=before,
                        to_cell=after,
                        index_tokens=65536,
                        from_loss=losses[before]["mean"],
                        to_loss=losses[after]["mean"],
                        change_nats_per_target=obs["mean"],
                        ci95_low=lo,
                        ci95_high=hi,
                        source_sha256=PINS[name],
                    )
                )
    return out


def table(data):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return stream.getvalue().encode()


def signed(value, places=6):
    return f"{value:+.{places}f}".replace("-", "−") if value else "0"


def text(x, y, value, size=20, color=INK, weight=400, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
        f'text-anchor="{anchor}" fill="{color}">{escape(value)}</text>'
    )


def line(x, y, end, bottom, ink=GRID, width=1):
    return (
        f'<line x1="{x:.3f}" x2="{end:.3f}" y1="{y}" y2="{bottom}" '
        f'stroke="{ink}" stroke-width="{width}"/>'
    )


def plot(d, x, y):
    query = d["effect"].startswith("second_")
    ink = QUERY if query else TOTAL if d["path"] == "overall" else CONTEXT
    low, high = (-0.0008, 0.0004) if query else (-0.03, 0.005)
    ticks = (-0.0008, -0.0004, 0, 0.0004) if query else (-0.03, -0.02, -0.01, 0, 0.005)

    def locate(v):
        return x + (v - low) / (high - low) * SPAN

    for tick in ticks:
        u = locate(tick)
        yield text(
            f"{u:.3f}",
            y - 18,
            signed(tick, 4 if query else (3 if tick > 0 else 2)),
            16,
            NOTE,
            400,
            "middle",
        )
        yield line(u, y - 12, u, y + 12, NOTE if tick == 0 else GRID, 2 if tick == 0 else 1)
    left, mu, right = d["ci95_low"], d["change_nats_per_target"], d["ci95_high"]
    require(low < left < mu < right < high, "interval exceeds axis")
    yield f'<g id="{d["panel"]}_{d["effect"]}">'
    label = f"{signed(mu)} [{signed(left)}, {signed(right)}]"
    yield f'<title>{d["panel"]} · {d["from_cell"]} to {d["to_cell"]} · {label}</title>'
    yield line(locate(left), y, locate(right), y, ink, 3)
    for value in (left, right):
        yield line(locate(value), y - 7, locate(value), y + 7, ink, 2)
    yield f'<circle cx="{locate(mu):.3f}" cy="{y}" r="6.5" fill="{ink}"/>'
    yield (
        f'<text x="{x+SPAN//2}" y="{y+30}" font-size="20" text-anchor="middle" fill="{INK}">'
        f'<tspan font-weight="700" fill="{ink}">{signed(mu)}</tspan> [{signed(left)}, {signed(right)}]</text>'
    )
    yield "</g>"


def figure(data):
    yield (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="916" '
        'viewBox="0 0 1280 916" role="img" aria-labelledby="title desc" '
        'font-family="Arial, Helvetica, sans-serif">'
    )
    title = "Shorter neural context and one fewer query"
    yield f'<title id="title">{title}</title>'
    yield (
        '<desc id="desc">At fixed F2 weights and lexical history, compare one query at 16K '
        "with two at 65K. The overall interval spans zero on continuous training histories. "
        "Packed development loss fell mainly with shorter context. Both orders give the "
        "same total. All four query intervals span zero.</desc>"
    )
    yield '<rect width="1280" height="916" fill="white"/>'
    yield text(32, 33, "FROZEN F2  ·  STEP 8,954  ·  SEED 42", 18, TOTAL, 700)
    yield text(
        1248,
        33,
        "Fixed 65,536-token lexical index  ·  Native reader with copying",
        19,
        NOTE,
        400,
        "end",
    )
    yield text(32, 80, title, 36, INK, 700)
    yield text(
        32,
        114,
        "From two queries at 65K to one at 16K. Negative values mean lower loss after the change, in nats per target.",
        21,
        NOTE,
    )
    yield line(32, 133, 1248, 133)
    yield text(32, 165, "Neural inference", 21, INK, 700)
    yield text(32, 193, "Paired 95% intervals", 18, NOTE)
    yield text(32, 221, "Full → reduced loss", 18, NOTE)
    for x, title, d, unit in zip(
        STARTS,
        ("Continuous training histories", "Reused packed development"),
        data[:2],
        ("records", "rows"),
        strict=True,
    ):
        mid = x + SPAN // 2
        yield text(mid, 165, title, 22, INK, 700, "middle")
        yield text(
            mid,
            193,
            f'{d["records"]} {unit}  ·  {d["pairs"]} pairs  ·  {d["targets"]:,} targets',
            18,
            NOTE,
            400,
            "middle",
        )
        yield text(
            mid, 221, f'{d["from_loss"]:.5f}  →  {d["to_loss"]:.5f}', 20, TOTAL, 600, "middle"
        )
    yield line(32, 237, 1248, 237)
    for letter, y, label in (
        ("A", 331, "Shorten the context first"),
        ("B", 553, "Drop the second query first"),
    ):
        yield f'<rect x="18" y="{y}" width="1244" height="44" rx="5" fill="#ECF2F5"/>'
        yield text(32, y + 30, letter, 23, TOTAL, 700)
        yield text(68, y + 30, label, 22, INK, 700)
    labels = (
        (280, "Overall change", "Both changes together", TOTAL),
        (418, "Shorten to 16K", "Keep both queries", CONTEXT),
        (502, "Drop query 2", "At 16K  ·  Finer scale", QUERY),
        (640, "Drop query 2", "At 65K  ·  Finer scale", QUERY),
        (724, "Shorten to 16K", "Keep one query", CONTEXT),
    )
    for i, (y, label, note, color) in enumerate(labels):
        if i in (2, 4):
            yield line(32, y - 42, 1248, y - 42)
        yield text(32, y + 3, label, 22, color, 700)
        yield text(32, y + 28, note, 18, NOTE)
        for x, d in zip(STARTS, data[i * 2 : i * 2 + 2], strict=True):
            yield from plot(d, x, y)
    yield line(32, 776, 1248, 776, NOTE, 1.5)
    yield text(
        32,
        809,
        "Shorter neural context accounts for most of the loss reduction on packed development text.",
        21,
        INK,
        700,
    )
    yield text(
        32,
        840,
        "The overall training interval and all four query intervals span zero. Equivalent performance remains untested.",
        19,
        NOTE,
    )
    yield text(
        32,
        870,
        "Both orders reuse the same four conditions. Component means add before rounding. Intervals are paired separately.",
        19,
        NOTE,
    )
    yield text(
        32,
        898,
        "Intervals use 10,000 paired draws within domain. Input and query counts alone cannot establish a speedup.",
        19,
        NOTE,
    )
    yield "</svg>"


def draw(data):
    return ("\n".join(figure(data)) + "\n").encode()


def build(write=False):
    data = rows(inputs())
    for ext, raw in (("csv", table(data)), ("svg", draw(data))):
        path = HERE / ("trade-8954." + ext)
        require(
            not path.is_symlink() and (not path.exists() or path.is_file()), "unsafe destination"
        )
        if write:
            path.unlink(missing_ok=True)
            with path.open("xb") as f:
                f.write(raw)
        require(
            path.is_file() and path.read_bytes() == raw, f"regenerate {path.name} with --render"
        )
        print(sha256(raw).hexdigest(), path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    build(parser.parse_args().render)
