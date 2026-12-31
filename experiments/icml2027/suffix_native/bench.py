"""Run or verify the registered synthetic C++ index microbenchmark on one Linux CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from .build import HERE, CXX, benchmark

LOCK = "e39812da63a6620ca0fbc784bb98f66516ae4175f50b146680fcbe57a483df73"
WIDTHS = (4096, 16384, 65536, 524288)
PATTERNS = ("uniform", "doubled", "cyclic")
CASES = [(h, name) for h in WIDTHS for name in PATTERNS]
LIMIT = 384 * 1024**2


def require(ok):
    if not ok:
        raise ValueError("invalid native benchmark evidence")


def source():
    names = ("DESIGN.md", "index.hpp", "benchmark.cpp", "build.py", "bench.py")
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names}


def summary(row):
    result = {}
    for stage in ("setup", "fill", "stream"):
        elapsed, process = zip(*(trial[stage] for trial in row["trials"]), strict=True)
        require(len(elapsed) == 7 and all(type(t) is int and t > 0 for t in (*elapsed, *process)))
        item = dict(
            median_ns=median(elapsed),
            min_ns=min(elapsed),
            max_ns=max(elapsed),
            median_cpu_ns=median(process),
        )
        if stage != "setup":
            n = row["steps"] if stage == "stream" else row["horizon"]
            item["tokens_s"] = round(n * 1e9 / item["median_ns"])
        result[stage] = item
    return result


def verify(data):
    require(data["protocol"] == LOCK and data["source"] == source())
    require(data["flags"] == list(CXX) and data["clock_columns"] == ["wall_ns", "process_ns"])
    require(data["warmup"] == 1 and data["repetitions"] == 7 and data["threads"] == 1)
    require(0 < data["address_limit_bytes"] <= LIMIT)
    require(len(data["rows"]) == len(CASES))
    for (h, pattern), row in zip(CASES, data["rows"], strict=True):
        steps = max(65536, h)
        require((row["horizon"], row["pattern"], row["steps"]) == (h, pattern, steps))
        require(row["array_bytes"] == 28 * h and row["input_bytes"] == 8 * (h + steps))
        require(row["handle_bytes"] == data["rows"][0]["handle_bytes"] > 0)
        require(row["result_bytes"] == data["rows"][0]["result_bytes"] > 0)
        require(0 < row["initial_rss_bytes"] <= row["peak_rss_bytes"] < LIMIT)
        require(
            row["active"] <= steps and 0 <= row["active"] <= row["candidates"] <= 4 * row["active"]
        )
        require(0 <= int(row["checksum"]) < 1 << 64)
        if pattern == "cyclic":
            require(row["candidates"] == 4 * steps)
        require(row["summary"] == summary(row))


def run():
    cap, hard = resource.getrlimit(resource.RLIMIT_AS)
    if cap == resource.RLIM_INFINITY or cap > LIMIT:
        cap = LIMIT
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    require(os.sched_getaffinity(0) == {cpu})
    model = next(
        row.split(":", 1)[1].strip()
        for row in Path("/proc/cpuinfo").read_text().splitlines()
        if row.startswith("model name")
    )
    result = dict(
        protocol=LOCK,
        source=source(),
        cpu=model,
        affinity_cpu=cpu,
        nice=os.nice(0),
        address_limit_bytes=cap,
        flags=list(CXX),
        compiler=subprocess.check_output([CXX[0], "--version"], text=True).splitlines()[0],
        clock_columns=["wall_ns", "process_ns"],
        warmup=1,
        repetitions=7,
        threads=1,
        rows=[],
    )
    with TemporaryDirectory() as temp:
        binary = benchmark(temp)
        for h, name in CASES:
            row = json.loads(subprocess.check_output([binary, str(h), name], text=True))
            row["summary"] = summary(row)
            result["rows"].append(row)
    verify(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text()))
        print("Verified source, inventory, storage and time summaries.")
    else:
        print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
