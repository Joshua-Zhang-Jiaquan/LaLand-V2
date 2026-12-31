"""Reproduce the static training schedule matrix from the public metadata."""

import argparse
import csv
from hashlib import sha256
import io
from xml.sax.saxutils import escape

from .records import ROOT, inputs, records

HERE = ROOT / "source_figure"
INK, MUTED, GRID = "#162F43", "#435C70", "#D6E2E9"
BLUE, RUST = "#115F89", "#9E4316"
COLUMNS = (
    (32, "Tokens", "width_tokens", INK),
    (282, "Slots", "ordinary_rows", INK),
    (405, "Intact", "intact_rows", INK),
    (573, "Windows", "selected_windows", INK),
    (710, "Records", "selected_records", INK),
    (838, "A fills", "a_selected_fills", BLUE),
    (994, "All records", "groups_size_qualified", INK),
    (1115, "Other", "other_records_ceiling", INK),
    (1246, "B fills", "b_other_fills_ceiling", RUST),
)


def tabulate(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def text(x, y, s, size=20, ink=INK, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{ink}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')


def line(x, y, end, bottom, ink=GRID, weight=1):
    return (f'<line x1="{x}" y1="{y}" x2="{end}" y2="{bottom}" '
            f'stroke="{ink}" stroke-width="{weight}"/>')


def highlights(row):
    yield text(32, 35, "CYCLE FOUR  ·  TRAINING SCHEDULE", 18, BLUE, 700)
    yield text(1246, 35, "Per reader  ·  110 releases  ·  540 source groups", 19, MUTED, 400, "end")
    yield text(32, 82, "Continuous history in 524K training rows", 35, INK, 700)
    yield line(32, 102, 1246, 102, MUTED, 1.5)
    yield line(342, 122, 342, 218)
    yield line(830, 122, 830, 218)
    counts = (
        (32, f'{row["intact_rows"]:,} of {row["ordinary_rows"]:,}',
         "ordinary 524K rows use", "one uninterrupted record"),
        (378, f'{row["targets_gt_262144"]:,} of {row["ordinary_targets"]:,}',
         "ordinary targets have >262,144 prior", f'tokens in the same record ({row["fraction_gt_262144"]:.5%})'),
        (866, f'{row["members_with_256_gt_262144"]} records in {row["rows_with_256_gt_262144"]} rows',
         f'contain all {row["disjoint_256_spans_gt_262144"]} disjoint spans of', "256 targets above that cutoff"),
    )
    for x, number, top, bottom in counts:
        yield text(x, 151, number, 31, BLUE, 700)
        yield text(x, 184, top)
        yield text(x, 211, bottom)


def matrix(rows):
    yield line(32, 239, 1246, 239, MUTED, 1.5)
    yield text(32, 274, "Width", 21, INK, 700)
    for x, heading in ((296, "Scheduled rows"), (652, "Selected source records"),
                       (1062, "540 groups by length")):
        yield text(x, 274, heading, 21, INK, 700, "middle")
    for i, (x, name, _, ink) in enumerate(COLUMNS):
        yield text(x, 307, name, 18, MUTED if ink == INK else ink, 700, "end" if i else "start")
    yield '<rect x="18" y="320" width="1244" height="48" fill="#EDF4F9"/>'
    for x in (165, 437, 867):
        yield line(x, 252, x, 512)
    for i, row in enumerate(rows):
        y = 320 + 48*i
        yield line(32, y, 1246, y)
        yield f'<g id="width-{row["width_tokens"]}">'
        for j, (x, _, key, ink) in enumerate(COLUMNS):
            bold = i == 0 or j == 0 or ink != INK
            yield text(x, y+32, f"{row[key]:,}", 22, ink, 700 if bold else 400,
                       "end" if j else "start")
        yield "</g>"
    yield line(32, 512, 1246, 512, MUTED, 1.5)


def figure(rows):
    first = rows[0]
    claim = (f'All four in-range 524K records are selected math records. '
             f'They could fill {first["a_fraction"]:.2%} of 524K slots.')
    action = "For language testing beyond 262,144 prior tokens, seek diverse intact records held out by source."
    yield ('<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="762" '
           'viewBox="0 0 1280 762" role="img" aria-labelledby="title desc" '
           'font-family="Arial, Helvetica, sans-serif">')
    yield '<title id="title">Single-record coverage and possible allocations by training width</title>'
    yield ('<desc id="desc">None of 1,536 scheduled ordinary rows at 524,288 tokens is intact. '
           f'{claim} The 540 groups have no other in-range records long enough. '
           'A and B are separate scenarios with one use per record, widest first.</desc>')
    yield '<rect width="1280" height="762" fill="white"/>'
    yield from highlights(first)
    yield from matrix(rows)
    yield text(32, 545, "Windows count complete, disjoint spans at one width at a time. "
               "One selected record can supply several windows.", 19, MUTED)
    yield text(32, 583, "A", 22, BLUE, 700)
    yield text(68, 583, "Repack selected records across stages using their full lengths.", 20)
    yield text(32, 616, "B", 22, RUST, 700)
    yield text(68, 616, "Other records only. The 1,024–1,048,576 token filter gives a ceiling before eligibility checks.", 20)
    yield text(32, 653, "Both scenarios preserve domain quotas, fill widest rows first and use each record once. "
               "Do not add A and B.", 19, MUTED)
    yield line(32, 674, 1246, 674)
    yield text(32, 710, claim, 21, INK, 700)
    yield text(32, 741, action, 20, MUTED)
    yield "</svg>"


def draw(rows):
    return ("\n".join(figure(rows)) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--render", action="store_true", help="Replace the local figure and CSV")
    write = parser.parse_args().render
    rows = records(*inputs())
    for suffix, raw in (("svg", draw(rows)), ("csv", tabulate(rows))):
        path = HERE / ("source-lengths." + suffix)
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
