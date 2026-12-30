"""Independently reconcile archived row traces and costs using standard Python."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

from . import predicted

HERE = Path(__file__).resolve().parent
SOURCE = "bcc21c4bde5487e9fafc2905df473b6f7443943f67c6e5545f68ebe02809d91e"
EVIDENCE = "29a369f2f6fbdf3e918d44b0f730e64c431ee9e35d2d1b3844abff0bd82f47e7"
GRID = tuple(product((1, 4, 16), ("diffusion", "ar"), ("native", "cast", "head", "both")))
GIB = 1 << 30


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def chunks(i):
    return [256 * (1 << j) for j in reversed(range(i.bit_length())) if (i >> j) & 1]


def row(index, r):
    n, d, s = GRID[index]
    fixed = dict(
        decoder=d,
        schedule=s,
        size="1b",
        positions=n * 4096,
        segment=4096,
        segments=n,
        group=16,
        outer_checkpoint=False,
        synthetic=True,
        stream_ce=256,
        parameters=1013403681,
        active_targets=n * (4096 if d == "ar" else 2048),
        nonzero_calls=2 * n,
        substitutions=["active CE nonzero count", "lexical alignment and ID range truth values"],
    )
    trainable = 1013403681 - 2 * 1536 * 128 - (4 * 1536 if d == "ar" else 0)
    fixed.update(
        trainable_parameters=trainable,
        gradient_elements=trainable,
        gradient_bucket_and_moments_bytes=12 * trainable,
        initial_bytes=4 * 1013403681 + 12 * trainable,
    )
    counts = predicted.expect(d, n, s)
    steps = [i * 4096 for i in range(n)]
    carry = dict(
        forward=steps, backward=steps[::-1], forward_chunks=[chunks(i + 1) for i in range(n)]
    )
    for k in ("kv_bytes", "raw_bytes", "index_bytes"):
        carry[k] = counts.pop(k)
    fixed.update(counts, carry=carry)
    numeric = {"sampled_peak_bytes", "forward_peak_bytes", "dispatch_events", "storage_samples"}
    ops = {"sampled_peak_operator", "forward_peak_operator"}
    require(type(r) is dict and set(r) == set(fixed) | numeric | ops, "unexpected row fields")
    require(encode({k: r[k] for k in fixed}) == encode(fixed), "counts or history mismatch")
    require(
        all(type(r[k]) is str and 0 < len(r[k]) <= 100 for k in ops)
        and all(type(r[k]) is int and r[k] > 0 for k in numeric)
        and r["initial_bytes"] <= r["forward_peak_bytes"] <= r["sampled_peak_bytes"]
        and 0 < r["storage_samples"] <= r["dispatch_events"],
        "storage coverage",
    )
    if n == 1:
        prior = json.loads(predicted.EVIDENCE.read_bytes())["metadata"][d][s]
        require(
            all(encode(r[k]) == encode(prior[k]) for k in r.keys() & prior.keys()),
            "fresh segment differs",
        )
    return r


def verify(data):
    require(type(data) is dict and set(data) == {"source", "rows"}, "wrong result type")
    require(sha256(encode(data["source"])).hexdigest() == SOURCE, "wrong trace source")
    require(
        sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == data["source"]["design"]
        and data["source"]["hardware_qualified"] is False
        and data["source"]["generated"] is True,
        "scope changed",
    )
    require(type(data["rows"]) is list and len(data["rows"]) == len(GRID), "missing settings")
    for i, r in enumerate(data["rows"]):
        row(i, r)
    return data


def packet(directory):
    require(
        not directory.is_symlink()
        and directory.is_dir()
        and {f.name for f in directory.iterdir()} == {f"{i}.json" for i in range(len(GRID))},
        "incomplete worker outputs",
    )
    source = None
    rows = []
    for i in range(len(GRID)):
        entry = directory / f"{i}.json"
        require(
            entry.is_file() and not entry.is_symlink() and 0 < entry.stat().st_size < 50_000,
            "unexpected trace file",
        )
        raw = entry.read_bytes()
        item = json.loads(raw)
        if not rows:
            source = item["source"]
        require(
            raw == encode(item)
            and set(item) == {"source", "setting", "result"}
            and type(item["setting"]) is int
            and item["setting"] == i
            and encode(item["source"]) == encode(source),
            "incorrect output",
        )
        rows.append(item["result"])
    return verify(dict(source=source, rows=rows))


def paired(a, b):
    packets = packet(a), packet(b)
    require(
        not any((a / f"{i}.json").samefile(b / f"{i}.json") for i in range(len(GRID))),
        "repeated files required",
    )
    require(encode(packets[0]) == encode(packets[1]), "different repetitions")
    return packets[0]


def read():
    raw = (HERE / "evidence.json").read_bytes()
    require(sha256(raw).hexdigest() == EVIDENCE, "different evidence")
    report = verify(json.loads(raw))
    require(encode(report) == raw, "noncanonical evidence")
    return report


def report(data):
    lookup = {k: v for k, v in zip(GRID, verify(data)["rows"], strict=True)}
    records = []
    for (n, d, s), r in lookup.items():
        fresh = lookup[1, d, s]
        cast = lookup[n, d, "cast"]
        change = r["matrix_flops"] - cast["matrix_flops"]
        peak = r["sampled_peak_bytes"]
        records.append(
            dict(
                positions=4096 * n,
                decoder=d,
                schedule=s,
                counted_flops_per_position=r["matrix_flops"] / r["positions"],
                change_in_matrix_flops_vs_cast=change,
                fraction_saved_vs_cast=-change / cast["matrix_flops"],
                sampled_peak_gib=peak / GIB,
                forward_peak_gib=r["forward_peak_bytes"] / GIB,
                peak_bytes_vs_one=peak - fresh["sampled_peak_bytes"],
                peak_bytes_vs_cast=peak - cast["sampled_peak_bytes"],
                casts=r["forward_casts"] + r["replay_casts"],
                end_archive_bytes=sum(
                    r["carry"][k] for k in ("kv_bytes", "raw_bytes", "index_bytes")
                ),
            )
        )
    return dict(hardware_qualified=False, records=records)


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("--pair", nargs=2, type=Path)
    args = cli.parse_args()
    sys.stdout.buffer.write(encode(paired(*args.pair) if args.pair else report(read())))
