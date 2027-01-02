"""Verify timing roster and original Python outputs. Render medians of paired ratios."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from backoff_state import START, lookup
from copy_path import require
from .bench import CAP_KIB, COLUMNS, NAMES, PAIRS, STREAMS, encode, evidence, fixed, stream


def _check_pair(trial, i):
    require(type(trial) is dict and set(trial) == {"first", *NAMES}
            and trial["first"] == NAMES[(i+1) % 2], "wrong order")
    for k in NAMES:
        row = trial[k]
        require(type(row) is list and len(row) == len(COLUMNS)
                and all(type(t) is int and 0 < t < 10**12 for t in row), "invalid time")


def verify(data):
    meta = fixed()
    require(type(data) is dict and set(data) == set(meta) | {
        "numpy", "compiler", "python", "peak_rss_kib", "cases"}
        and encode(meta) == encode({k: data[k] for k in meta})
        and type(data["peak_rss_kib"]) is int and 0 < data["peak_rss_kib"] < CAP_KIB
        and all(isinstance(data[k], str) and 1 <= len(data[k]) <= 64
                and data[k].isprintable() for k in ("numpy", "python", "compiler")),
        "invalid benchmark settings")
    require(type(data["cases"]) is list and len(data["cases"]) == len(STREAMS), "missing case")
    for case, name in zip(data["cases"], STREAMS, strict=True):
        ids = stream(name)
        reader = lookup.Index(ids[:START])
        rows = []
        for y in ids[START:].tolist():
            rows.append(reader.lookup())
            reader.append(y)
        rows.append(reader.lookup())
        del reader
        expected = evidence(name, ids, rows)
        require(type(case) is dict and set(case) == set(expected) | {"trials"}
                and encode(expected) == encode({k: case[k] for k in expected})
                and type(case["trials"]) is list and len(case["trials"]) == PAIRS,
                "different stream, postings or pair count")
        for i, trial in enumerate(case["trials"]):
            _check_pair(trial, i)
    return data


def stats(pairs, column):
    x, y = ([p[k][column] for p in pairs] for k in NAMES)
    ratios = [a/b for a, b in zip(x, y, strict=True)]
    return (median(x)/1e6, median(y)/1e6, median(ratios), min(ratios), max(ratios),
            sum(a > b for a, b in zip(x, y, strict=True)))


def render(data):
    verify(data)
    lines = ["# Short-key index on generated 524K streams", "",
             "[Design](DESIGN.md) · [Measurements](result.json) · [Reproduction](README.md)", "",
             "One CPU thread and eight measured pairs per stream after one discarded warmup pair. "
             "Times are medians in milliseconds. Ratios divide the original NumPy time by packed "
             "time within each pair. Wins count pairs with a lower packed time.", "",
             "| Stream | Stage | Clock | NumPy ms | Packed ms | Median ratio | Range | Wins |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for case in data["cases"]:
        for j, label in enumerate(COLUMNS):
            phase, clock, _ = label.split("_")
            a, b, ratio, lo, hi, wins = stats(case["trials"], j)
            lines.append(f"| {case['stream']} | {phase} | {clock} | {a:.3f} | {b:.3f} | "
                         f"{ratio:.2f}× | {lo:.2f}–{hi:.2f} | {wins}/{PAIRS} |")
    old, new = (data["array_bytes"][k] for k in NAMES)
    lines += ["", f"The original arrays occupy {old:,} bytes. Packed arrays occupy {new:,} bytes "
              f"({1-new/old:.2%} less), plus 116 bytes for counters and the output buffer. "
              "Array counts exclude Python objects, transient allocations and caller inputs.", "",
              "Prefill covers 524,032 accepted IDs. Online times cover 256 lookup and append pairs "
              "through Python. Both paths materialized identical ordered results at every query and "
              "the final untimed lookup. The four-ID gate, scoring, compilation and loading are excluded.", "",
              "These synthetic timings depend on the machine and stream. They cannot establish "
              "end-to-end inference speed. Collisions can require linear searches."]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("file", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    raw = args.file.read_bytes()
    require(sha256(raw).hexdigest() == args.sha256, "wrong result digest")
    data = json.loads(raw)
    require(encode(data) + b"\n" == raw, "noncanonical evidence")
    print(render(data))
