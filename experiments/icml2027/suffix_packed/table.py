"""Recalculate the two fixed timing studies without building any C++."""

from fractions import Fraction
from statistics import median
import json
from hashlib import sha256

from .bench import read, check, HERE
from .delayed import verify, PRIOR

DELAYED = "4549e5476e82bf13827952902c0ccf226795019da4ce93c6ebcf933ad21dd41d"


def packets():
    a = read(HERE / "eager.json", PRIOR)
    b = (HERE / "delayed.json").read_bytes()
    check(sha256(b).hexdigest() == DELAYED)
    return a, verify(json.loads(b))["timing"]


def by_path(case):
    """Warmup and even pairs use reference first. Odd pairs use packed first."""
    return tuple(
        tuple(pair[::-1] if i % 2 else pair)
        for i, pair in enumerate(case["pairs"])
        if i
    )


def ratios(case, column):
    return tuple(Fraction(q[column], r[column]) for r, q in by_path(case))


def level(case, column):
    return tuple(
        median(p[column] for p in group) / 1000000
        for group in zip(*by_path(case), strict=True)
    )


def interval(row, k):
    x = ratios(row, k)
    return f"{float(median(x)):.3f} [{float(min(x)):.3f}, {float(max(x)):.3f}]"


def primary(data):
    (main,) = [
        x for x in data["cases"] if x["horizon"] == 524288 and x["stream"] == "doubled"
    ]
    r = ratios(main, 3)
    return main, sum(x < 1 for x in r), all(x < 1 for x in r)


def table():
    names = ("Eager", "Delayed")
    reports = packets()
    checks = sum(c["comparisons"] for c in reports[0]["cases"])
    rows = [
        "# A fixed 4 MiB continuation index at 524,288 positions",
        "",
        f"Each implementation matched all returned triples from the 28-byte reference at {checks:,} generated prefix positions, including empty lookups. The two studies reuse the same streams. Each packed array holds 8 bytes per token, saving {100*(1-8/28):.2f}%.",
        "",
        "## Primary comparison",
        "",
        "On the doubled 524,288 stream, each pair starts with a full prompt and includes 524,288 online decisions. A positive CPU timing decision requires a ratio strictly below 1 in all eight measured pairs. The original implementation is measured again in each study.",
        "",
        "| Implementation | Reference CPU ms | Packed CPU ms | Paired CPU ratio [range] | Faster pairs | Criterion met |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, data in zip(names, reports, strict=True):
        x, n, ok = primary(data)
        a, b = level(x, 3)
        rows.append(
            f"| {name} | {a:.3f} | {b:.3f} | {interval(x,3)} | {n}/8 | {'Yes' if ok else 'No'} |"
        )
    rows += [
        "",
        "Times are medians. The ratio is the median of the individual packed times divided by their paired reference times. The two sets of times are separate measurements. Their difference cannot isolate the effect of changing the filtering rule.",
        "",
        "## Storage and collision stress",
        "",
        "Array sizes in MiB exclude input vectors, allocator overhead, stack and other model state. Each packed object adds 24 bytes and the reference object adds 40. The collision columns count entries examined on a query with zero matches under a forced single bucket.",
        "",
        "| Tokens | Reference MiB | Packed MiB | Reference visits | Eager visits | Delayed visits |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    record = json.loads((HERE / "delayed.json").read_bytes())
    counts = record["provenance"]["visits"]
    for a, b, c in zip(
        counts["eager"][2::4],
        counts["eager"][3::4],
        counts["delayed"][3::4],
        strict=True,
    ):
        h = a[0]
        rows.append(
            f"| {h:,} | {28*h/2**20:.3f} | {8*h/2**20:.3f} | {a[2]} | {b[2]} | {c[2]:,} |"
        )
    rows.extend(
        [
            "",
            "The reference visits one record per distinct key. Eager and delayed count posting visits. On the all-zero hit, the reference locates the first record in one visit and both packed versions stop after four visits. All three return the same four triples. These forced collisions show a possible cost of delaying removal.",
            "",
            "## All recorded timings",
            "",
            "Ratios below 1 favor packed. Each value shows the median and range of eight matched ratios. Fill covers H appends. Online covers max(H, 65,536) lookups followed by appends. Process CPU and elapsed time exclude construction. The experiment uses one CPU core on a shared host. Elapsed time includes scheduling delays.",
        ]
    )
    for name, data in zip(names, reports, strict=True):
        rows.extend(
            [
                "",
                f"### {name}",
                "",
                "| H | Stream | Fill CPU | Online CPU | Fill elapsed | Online elapsed |",
                "|---:|---|---:|---:|---:|---:|",
            ]
        )
        for x in data["cases"]:
            row = " | ".join(interval(x, k) for k in (1, 3, 0, 2))
            rows.append(f"| {x['horizon']:,} | {x['stream']} | {row} |")
    rows.extend(
        [
            "",
            f"Both used {reports[0]['processor']} at CPU {reports[0]['cpu']} with niceness {reports[0]['nice']}. A warmup pair is retained but excluded in every case. These isolated measurements cannot establish serving speed, peak process memory or behavior on a GPU.",
            "",
            f"[First design](DESIGN.md) · [Eager raw trials](eager.json) · [Follow-up design](DELAYED.md) · [Delayed raw trials](delayed.json)",
            "",
            f"Eager SHA-256 `{PRIOR}`",
            "",
            f"Delayed SHA-256 `{DELAYED}`",
        ]
    )
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    print(table(), end="")
