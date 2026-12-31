"""Verify the shared-pointer SVG and CSV, or regenerate both with --render."""

import argparse
import csv
from hashlib import sha256
import io
import json
from math import isclose, isfinite
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "pointer_posterior" / "evidence"
PINS = {
    "f1-8834.json": "d3e15fd50a3a60553fc3e74882e0851850ebdd595e722f7fd416f747613c0485",
    "f2-8834.json": "9bce17e6beb4a4b3fafabd96af6f9442c3bfbf91c311aeaa4c9e90f301b7a359",
    "paired.json": "105f434426b321e027d80cd75b23139124b868394b8f6772e8579e9946a8a709",
}
READERS = ("F1", "F2")
DOMAINS = ("english", "chinese", "math", "qa")
COMPARISONS = (
    ("cued", "static", "static_gain"),
    ("cued", "posterior", "cued_minus_posterior"),
    ("static", "posterior", "static_minus_posterior"),
    ("reset", "posterior", "reset_minus_posterior"),
    ("static", "reset", "static_minus_reset"),
)
LABELS = {"cued": ("Cue only",), "static": ("Static mix",),
          "posterior": ("256-token", "posterior"), "reset": ("32-token", "reset")}
INK, MUTED, GRID = "#142C40", "#435D70", "#D5E0E7"
BLUE, RUST = "#115F89", "#A44716"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(raw, pin):
    check(sha256(raw).hexdigest() == pin, "Unexpected evidence digest")
    return json.loads(raw)


def inputs():
    return tuple(pinned((ROOT / name).read_bytes(), pin) for name, pin in PINS.items())


def fields(obj, **expected):
    for key, value in expected.items():
        check(type(obj.get(key)) is type(value) and obj[key] == value, f"Unexpected {key}")


def close(x, y):
    check(isclose(x, y, abs_tol=1e-12, rel_tol=0), "Inconsistent paired arithmetic")


def verify(f1, f2, paired):
    fields(paired, documents=236, draws=10000, targets_per_reader=60416, seed=42,
           step=8834, split="development")
    first = f1["binding"]
    for arm, report in zip(READERS, (f1, f2), strict=True):
        fields(report, documents=236, domains=4, targets=60416, draws=10000, seed=42)
        b = report["binding"]
        fields(b, split="development", version="shared-pointer-v1", precision="cpu-bf16",
               panel=paired["panel"], implementation=first["implementation"],
               reference=first["reference"], proof=first["proof"])
        fields(b["model"], arm=arm, seed=42, cycle=4, step=8834, positions=4631290880,
               release=first["model"]["release"], source=first["model"]["source"])
        fields(paired["inputs"][arm], checkpoint=b["model"]["checkpoint"],
               receipt=report["receipt"], sha256=PINS[f"{arm.lower()}-8834.json"])
        fields(report["usage"], suffixes=236, total_blocks=1888, decoder_calls=236,
               vocabulary_rows=60416)
        for method in LABELS:
            losses = [report["results"][slot]["nll"][method] for slot in ("all","first","later")]
            check(all(isfinite(n) and n > 0 for n in losses), "Invalid pointer loss")
            close(losses[0], (losses[1] + 31 * losses[2]) / 32)


def validate(effect):
    low, high = effect["ci95"]
    check(isfinite(low) and low <= effect["mean"] <= high and isfinite(high), "Bad interval")
    check(set(effect["domains"]) == set(DOMAINS), "Unexpected domain panel")
    close(effect["mean"], sum(effect["domains"].values()) / 4)
    p, n = effect["improved"], effect["worse"]
    check(type(p) is type(n) is int and min(p, n) >= 0 and p+n <= 236, "Invalid sign counts")


def records(f1, f2, paired):
    """Use each published paired interval, including direct F2 minus F1 effect differences."""
    verify(f1, f2, paired)
    data = []
    for base, alt, key in COMPARISONS:
        posthoc = key == "static_minus_reset"
        effects = {}
        for arm, report in zip(READERS, (f1, f2), strict=True):
            all_slots = report["results"]["all"]
            effect = (paired["posthoc"]["all"][arm] if posthoc else all_slots["contrasts"])[key]
            close(effect["mean"], all_slots["nll"][base] - all_slots["nll"][alt])
            effects[arm] = effect
        delta = (paired["posthoc"]["all"]["F2_minus_F1"] if posthoc
                 else paired["paired"]["all"]["F2_minus_F1_effects"])[key]
        effects["F2_minus_F1"] = delta
        for arm, effect in effects.items():
            validate(effect)
            nll = {"F1": f1, "F2": f2}[arm]["results"]["all"]["nll"] if arm in READERS else {}
            primary = arm == "F2" and key == "cued_minus_posterior"
            status = "post hoc" if posthoc else "primary" if primary else "control"
            data.append(dict(
                reader=arm, baseline=base, alternative=alt, contrast=key, status=status,
                baseline_nll=nll.get(base), alternative_nll=nll.get(alt),
                gain=effect["mean"], ci95_low=effect["ci95"][0], ci95_high=effect["ci95"][1],
                positive=effect["improved"], negative=effect["worse"],
                tied=236-effect["improved"]-effect["worse"], documents=236,
                targets_per_reader=60416, draws=10000, step=8834, seed=42,
            ))
        close(delta["mean"], effects["F2"]["mean"] - effects["F1"]["mean"])
        for d in DOMAINS:
            close(delta["domains"][d], effects["F2"]["domains"][d] - effects["F1"]["domains"][d])
    return data


def tabulate(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def text(x, y, s, size=20, fill=INK, weight=400, anchor="start"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')


def line(x, y, end, bottom, color=GRID, width=1):
    return (f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{end:.2f}" y2="{bottom:.2f}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def signed(x, places=5):
    return f"{x:+.{places}f}".replace("-", "−") if x else "0"


def label(x, y, method, note=False):
    lines = LABELS[method]
    if note:
        lines = (*lines, "Post hoc")
    for i, value in enumerate(lines):
        offset = 23*i - (len(lines)-1)*11.5
        style = (17, RUST, 600) if value == "Post hoc" else (20, INK, 400)
        yield text(x, y+7+offset, value, *style)


def observation(row, y):
    first = row["reader"] == "F1"
    color = BLUE if first else RUST
    low, mean, high = (row[k] for k in ("ci95_low", "gain", "ci95_high"))
    left, x, right = (505 + 20000*v for v in (low, mean, high))
    check(425 <= left < x < right <= 865, "Interval exceeds chart scale")
    yield f'<g id="{row["reader"]}-{row["contrast"]}">'
    title = (f'{row["reader"]}, {row["baseline"]} minus {row["alternative"]}, '
             f'{signed(mean,7)} [{signed(low,7)}, {signed(high,7)}], {row["status"]}')
    yield f'<title>{title}</title>'
    yield text(344, y+7, row["reader"], 20, color, 700, "middle")
    yield line(left, y, right, y, color, 3)
    for cap in (left, right):
        yield line(cap, y-7, cap, y+7, color, 2)
    if first:
        yield f'<circle cx="{x:.2f}" cy="{y}" r="6" fill="{color}"/>'
    else:
        yield f'<rect x="{x-5:.2f}" y="{y-5}" width="10" height="10" fill="{color}"/>'
    yield text(989, y+7, signed(mean), 20, color, 700, "end")
    yield text(1248, y+7, f"[{signed(low)}, {signed(high)}]", 20, INK, 400, "end")
    yield "</g>"


def figure(rows):
    arms = [r for r in rows if r["reader"] in READERS]
    check(len(arms)==10 and all(r["ci95_low"]>0 for r in arms[:4])
          and all(r["ci95_high"]<0 for r in arms[4:8])
          and all(r["ci95_low"]<0<r["ci95_high"] for r in arms[8:]),
          "Caption inconsistent with reported signs")
    title = "Two pointer distributions with one shared decoder"
    finding = "Static mixing beat cueing alone and the 256-token posterior for both readers."
    scope = "The 32-token reset versus static comparison was post hoc. Both intervals include zero."
    yield ('<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="708" '
           'viewBox="0 0 1280 708" role="img" aria-labelledby="title desc" '
           'font-family="Arial, Helvetica, sans-serif">')
    yield f'<title id="title">{title}</title>'
    yield ('<desc id="desc">Paired loss differences on 236 development documents. Positive '
           'values favor the alternative. Circles denote F1 and squares denote F2. '
           f'{finding} {scope}</desc>')
    yield '<rect width="1280" height="708" fill="white"/>'
    yield text(32, 36, "16K DEVELOPMENT  ·  236 DOCUMENTS", 18, BLUE, 700)
    yield text(1248, 36, "Step 8,834  ·  Seed 42  ·  60,416 targets per reader", 19, MUTED, 400, "end")
    yield text(32, 85, title, 35, INK, 700)
    yield text(32, 121, "Gain = baseline loss − alternative loss in nats per target. "
               "Positive values favor the alternative.", 21, MUTED)
    yield line(32, 142, 1248, 142, MUTED, 1.5)
    for x, name, anchor in ((32, "Baseline", "start"), (178, "Alternative", "start"),
                            (344, "Reader", "middle"), (989, "Gain", "end"),
                            (1248, "Paired 95% interval", "end")):
        yield text(x, 179, name, 18, MUTED, 700, anchor)
    for i in range(-1, 5):
        x = 505 + 80*i
        yield text(x, 179, signed(.004*i, 3), 17, MUTED, 400, "middle")
        yield line(x, 193, x, 593, GRID if i else MUTED, 1 if i else 2)
    for i in range(5):
        center = 233 + 80*i
        yield line(32, center-40, 1248, center-40)
        a,b = arms[2*i:2*i+2]
        yield from label(32, center, a["baseline"], a["status"]=="post hoc")
        yield from label(178, center, a["alternative"])
        yield from observation(a,center-16)
        yield from observation(b,center+16)
    yield line(32, 593, 1248, 593, MUTED, 1.5)
    yield text(32, 628, finding, 21, INK, 700)
    yield text(32, 659, scope, 20, MUTED)
    yield text(32, 689, "The primary comparison was F2 cue only versus posterior. "
               "Intervals use 10,000 paired document draws.", 19, MUTED)
    yield "</svg>"


def draw(rows):
    return ("\n".join(figure(rows)) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--render", action="store_true")
    write = parser.parse_args().render
    rows = records(*inputs())
    for suffix, raw in (("svg", draw(rows)), ("csv", tabulate(rows))):
        path = HERE / ("pointer-8834." + suffix)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise SystemExit(f"Unsafe output location for {path.name}")
        if write:
            path.unlink(missing_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
        if not path.is_file() or path.read_bytes() != raw:
            raise SystemExit(f"Regenerate {path.name} with --render")
        print(sha256(raw).hexdigest(), path.name)


if __name__ == "__main__":
    main()
