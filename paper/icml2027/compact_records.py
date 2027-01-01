"""Replay the generated CPU request and two independent continuation index timings."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/compact.tex"
SHORT = "short_time_262/trained-11650.json"
EAGER, DELAYED = "suffix_packed/eager.json", "suffix_packed/delayed.json"
SOURCES = {
    SHORT: "90322ea56982be605571c65245eeafec74823abc991641b1b67d05d1f7118ae5",
    EAGER: "a275dc9aa72f62304911d26f06f99a1af07f09c8276139a0072adac11c67489a",
    DELAYED: "4549e5476e82bf13827952902c0ccf226795019da4ce93c6ebcf933ad21dd41d",
}
DESIGNS = {
    "short_time_262/DESIGN.md": "4be82b63d4f27f54c42e872017bee5ba74f41b74fb9b2e511f9628dc9f63ebf6",
    "suffix_packed/DESIGN.md": "f18b1f74c55bf02f8fea8c3259e1fbf8c926a9ad44d5e37398d46cfb6ed3f76d",
    "suffix_packed/DELAYED.md": "19b8deff2a60cbd988d7a899d4008d1c5dfa9ade83c460312c90c9f43b8c3aa9",
}
PREFIX = 262144 - 256
WIDTHS = (4096, 16384, 65536, 131072, 262144, 524288)
H = WIDTHS[-1]


def need(condition):
    if not condition:
        raise ValueError("inconsistent CPU timing or continuation evidence")


def encoded(value):
    # All three archives use the same encoding. Preserve integer, boolean and float types.
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def load():
    data = {}
    for name, pin in (DESIGNS | SOURCES).items():
        raw = (INPUTS / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        if name in SOURCES:
            data[name] = json.loads(raw)
    return data


def fields(record, **expected):
    need(encoded({k: record.get(k) for k in expected}) == encoded(expected))


def audit(record):
    fields(
        record, arm="F2", cycle=4, seed=42, step=11650, positions=8926258176, width=262144,
        batch=1, threads=1, precision="BF16", split="generated", device="cpu",
        design=DESIGNS["short_time_262/DESIGN.md"], version="short-time-262-v1",
    )
    need(len(record["decisions"]) == 5 and record["decisions"][-1] == record["pins"]["chain"])
    need(record["inputs"]["clean"] != record["inputs"]["repeat"])
    timed = {}
    for label in ("clean", "repeat"):
        group = record["audit"][label]
        sizes = []
        for path, width in (("L", PREFIX), ("S", 3840)):
            ref, row = group[path]["native"], group[path]["prepared"]
            for k in ("trace", "storage", "commits", "timeline"):
                need(row[k] == ref[k])
            result = row["result"]
            need(result["observed"] == ref["result"]["observed"])
            fields(
                result["observed"], accepted=64, active=64 if label == "repeat" else 0,
                prefix=width, lexical=PREFIX, prefill_queries=0, decode_queries=4,
            )
            fields(
                result["work"], neural_prefix=width, lexical_prefix=PREFIX,
                queries_per_block=2, blocks=2, commits=2, accepted=64, layers=28,
                body_positions_per_layer=64, pointer_positions=32 * 64, vocab_positions=64,
            )
            for state, offset in zip(row["storage"], (0, 32, 64), strict=True):
                n, p = width + offset, PREFIX + offset
                fields(
                    state, neural=n, continuation_ids=p, posting_ids=p - 4,
                    keys=PREFIX - 16 if label == "repeat" else p - 4,
                    archived_id_bytes=4 * n, archived_kv_bytes=2 * 2 * 64 * 2 * n,
                )
            sizes.append([state["container_bytes"] for state in row["storage"]])
            if label == "repeat":
                timed[path] = result
        need(sizes[0] == sizes[1])
    return timed


def stats(values):
    return dict(values=values, median=median(values), minimum=min(values), maximum=max(values))


def request(record):
    expected = audit(record)
    reports = {}
    for axis, clock in enumerate(("cpu", "wall")):
        short, long = [], []
        last = 0
        orders = ("SL", "SL", "LS", "LS", "SL")
        for i, (pair, order) in enumerate(zip(record["trials"], orders, strict=True)):
            for trial, key in zip(pair, order, strict=True):
                fields(trial, path=key, result=expected[key])
                stamps = trial["stamps"]
                need(len(stamps) == 6 and all(len(t) == 2 for t in stamps))
                points = [t[axis] for t in stamps]
                need(all(type(x) is int for x in points) and last < points[0])
                last = points[-1]
                deltas = [y - x for x, y in zip(points, points[1:])]
                need(all(x > 0 for x in deltas) and trial[clock] == deltas)
                if i:  # Exclude the first pair only.
                    a, b, c, d, e = deltas
                    target = short if key == "S" else long
                    target.append(dict(
                        setup=a, prefill_only=b, prefill=a + b, first=c, through_first=a + b + c,
                        next63=d, decode=c + d, release=e, total=sum(deltas),
                    ))
        centers = {}
        for key, rows in (("S", short), ("L", long)):
            centers[key] = {k: median(x[k] for x in rows) for k in rows[0]}
        ratios, savings = {}, {}
        for phase in short[0]:
            pairs = [(s[phase], l[phase]) for s, l in zip(short, long, strict=True)]
            ratios[phase] = stats([l / s for s, l in pairs])
            savings[phase] = stats([100 * (1 - s / l) for s, l in pairs])
        reports[clock] = dict(median_ns=centers, long_over_short=ratios, short_savings_pct=savings)
    need(encoded(reports) == encoded(record["report"]))
    return reports["cpu"]


def paired(rows):
    """Even pairs start with the native path. Pair zero is the excluded warmup."""
    need(len(rows) == 9)
    fill, online = [], []
    for i, pair in enumerate(rows):
        need(len(pair) == 2)
        for trial in pair:
            need(len(trial) == 4 and all(type(t) is int and t > 0 for t in trial))
        if i:
            native, packed = pair[i % 2], pair[1 - i % 2]
            fill.append(packed[1] / native[1])
            online.append(packed[3] / native[3])
    return dict(
        fill=stats(fill), online=stats(online), wins=sum(x < 1 for x in online),
        lower=all(x < 1 for x in online),
    )


def indexes(eager, delayed):
    follow, proof = delayed["timing"], delayed["provenance"]
    fields(proof, parent=SOURCES[EAGER], plan=DESIGNS["suffix_packed/DELAYED.md"])
    need(eager["source"]["packed"]["DESIGN.md"] == DESIGNS["suffix_packed/DESIGN.md"])
    # Native token, bucket head and four posting slots. Packed ID, gap, head and tag.
    native, packed = 8 + 4 + 4 * 4, (18 + 19 + 20 + 7) // 8
    fields(
        eager, threads=1, version=1, synthetic=True, pairs=8, warmups=1,
        array_bytes_per_position=[native, packed], object_bytes=[40, 24],
        paths=["native", "packed"],
        columns=["fill_elapsed_ns", "fill_cpu_ns", "online_elapsed_ns", "online_cpu_ns"],
    )
    need(eager.keys() == follow.keys())
    fields(follow, **{k: v for k, v in eager.items() if k != "cases"})
    compared = 0
    grid = [(h, s) for h in WIDTHS for s in ("uniform", "doubled", "cyclic")]
    for (h, stream), early, late in zip(grid, eager["cases"], follow["cases"], strict=True):
        steps = max(h, 65536)
        # Doubled groups of 32 yield 28 interior and one boundary hit per 64 tokens.
        active = steps * {"uniform": 0, "doubled": 29, "cyclic": 64}[stream] // 64
        fields(
            early, horizon=h, stream=stream, steps=steps, comparisons=1 + h + steps,
            active=active, candidates=active * (4 if stream == "cyclic" else 1),
        )
        fields(late, **{k: v for k, v in early.items() if k != "pairs"})
        compared += early["comparisons"]  # Both studies replayed the same prefixes.
        pair = [paired(x["pairs"]) for x in (early, late)]
        if (h, stream) == (H, "doubled"):
            primary = pair

    # Hit on a constant stream, then a forced miss with three boundary keys.
    # Native keeps one node per key, eager keeps four zeros, delayed keeps all posts.
    for kind, row in zip(("eager", "delayed"), primary, strict=True):
        visits = []
        for h in WIDTHS:
            miss = 4 + 3 if kind == "eager" else h - 4
            visits.extend([[h, 0, 1, 4], [h, 0, 4, 4], [h, 1, 1 + 3, 0], [h, 1, miss, 0]])
        need(encoded(visits) == encoded(proof["visits"][kind]))
        row["miss"] = visits[-1][2]
    need(compared == 6352914 and 2 * packed <= native)
    return dict(
        compared=compared, primary=primary, native=H * native, packed=H * packed,
        reference_miss=visits[-2][2], savings=100 * (1 - packed / native),
    )


def render(data):
    need(data.keys() == SOURCES.keys())
    for k, pin in SOURCES.items():
        need(sha256(encoded(data[k])).hexdigest() == pin)
    cpu = request(data[SHORT])
    arrays = indexes(data[EAGER], data[DELAYED])
    phase = cpu["median_ns"]
    total = cpu["short_savings_pct"]["total"]
    lines = []
    for name, row in zip(("Eager", "Delayed"), arrays["primary"], strict=True):
        need(not row["lower"])
        online = row["online"]
        lines.append(
            rf"{name} & {row['fill']['median']:.3f} & {online['median']:.3f} "
            rf"[{online['minimum']:.3f}, {online['maximum']:.3f}] "
            rf"& {row['wins']}/8 & {row['miss']:,} \\"
        )
    table = "\n".join(lines)
    return rf"""\subsection{{Prefill, decoding and index storage}}
We timed F2 (step 11,650, BF16, batch one) on one CPU thread.
Both paths indexed all {PREFIX:,} tokens of one generated prompt
with a repeated suffix. Shortening the neural prefix from the
full prompt to 3,840 tokens reduced median prefill
time from {phase['L']['prefill_only']/1e9:.2f} to {phase['S']['prefill_only']/1e9:.2f} CPU seconds.
Decoding 64 forced decisions took {phase['L']['decode']/1e9:.2f} and
{phase['S']['decode']/1e9:.2f} seconds, respectively. Including setup and release,
median paired savings were {total['median']:.2f}\% across four counterbalanced pairs.

\begin{{table}}[!ht]
\caption{{Index alone at {H:,} positions on repeated 32-token
groups. Fill and online (lookup and append) give median paired
CPU time ratios, packed over reference. Each study retimed the
reference. Brackets give the range. Wins count lower online times.
Visits count entries examined on a forced single-bucket miss
({arrays['reference_miss']} for the reference).}}
\label{{tab:compact}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{2.5pt}}
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
Filter & Fill & Online & Wins & Visits \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{table}}

Both packed indexes in Table~\ref{{tab:compact}} matched reference
outputs on the same {arrays['compared']:,} generated prefixes. Packing reduced
array payload from {arrays['native']//2**20} to {arrays['packed']//2**20} MiB
({arrays['savings']:.2f}\%) at {H:,} positions. Peak memory was unmeasured.
Filtering duplicates on insertion (eager) or lookup (delayed)
fell short of the required eight online wins. These runs leave
language quality and GPU speed open.
"""


def verify():
    need(TEX.read_text() == render(load()))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
