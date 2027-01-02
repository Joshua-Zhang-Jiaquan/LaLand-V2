"""One CPU thread. Generated 524K streams and freshly built code only."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
import platform
import resource
from subprocess import check_output
from time import perf_counter_ns, process_time_ns

import numpy as np

from backoff_state import START, TARGETS, lookup
from copy_path import LIMIT, require
from . import ARRAY_BYTES, CXX, HERE, built

DESIGN = "b89d5cde2547b67fe9a85643e45359e4b386ccd99abf9f862faabd4ab8e9bb3e"
STREAMS = ("ordinary", "duplicate", "concentrated")
NAMES = ("numpy", "packed")
COLUMNS = ("prefill_cpu_ns", "prefill_wall_ns", "online_cpu_ns", "online_wall_ns")
PAIRS = 8
CAP_KIB = 200000


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def fixed():
    paths = ("short_index/DESIGN.md", "short_index/index.cpp", "short_index/__init__.py",
             "short_index/bench.py", "suffix_native/build.py", "backoff_state/lookup.py",
             "backoff_state/__init__.py", "copy_path/__init__.py")
    source = {p: sha256((HERE.parent / p).read_bytes()).hexdigest() for p in paths}
    require(source[paths[0]] == DESIGN, "changed registered design")
    return dict(version="short-index-v1", generated=True, threads=1, seed=42,
                prefix=START, steps=TARGETS, warmup_pairs=1, pairs=PAIRS,
                source=source, columns=list(COLUMNS), flags=[*CXX, "-fPIC", "-shared"],
                array_bytes=dict(numpy=40*START-72, packed=ARRAY_BYTES),
                packed_control_and_output_bytes=116)


def stream(name):
    rng = np.random.Generator(np.random.PCG64([42, STREAMS.index(name)]))
    n = (START + TARGETS) // (2 if name == "duplicate" else 1)
    ids = rng.integers(0, 8 if name == "concentrated" else LIMIT, n, dtype="<u4")
    if name == "duplicate":
        ids = np.tile(ids, 2)
    ids.flags.writeable = False
    return ids


def capture(factory, prefix, accepted):
    """The timing windows exclude checks and an additional terminal lookup."""
    rows = [None] * TARGETS
    t0, c0 = perf_counter_ns(), process_time_ns()
    reader = factory(prefix)
    cpu0, wall0 = process_time_ns() - c0, perf_counter_ns() - t0
    try:
        t1, c1 = perf_counter_ns(), process_time_ns()
        for i, y in enumerate(accepted):
            rows[i] = reader.lookup()
            reader.append(y)
        cpu1, wall1 = process_time_ns() - c1, perf_counter_ns() - t1
        require(reader.position == START+TARGETS, "incomplete stream")
        rows.append(reader.lookup())
        if factory is lookup.Index:
            size = reader.prefix.nbytes + sum(k.nbytes+p.nbytes for k, p, _ in reader.tables)
            require(size == 40*START-72, "changed original array payload")
        else:
            require(reader.storage_bytes == ARRAY_BYTES+116, "changed packed storage")
        return [cpu0, wall0, cpu1, wall1], rows
    finally:
        if factory is not lookup.Index:
            reader.close()


def evidence(name, ids, rows):
    return dict(stream=name, inputs=sha256(ids.tobytes()).hexdigest(),
                output=sha256(encode(rows)).hexdigest(),
                votes=[sum(len(r[j]) for r in rows[:-1]) for j in range(3)])


def measure(library, name):
    ids = stream(name)
    prefix, accepted = ids[:START], ids[START:].tolist()
    factories = dict(numpy=lookup.Index, packed=library.index)
    reference = None
    trials = []
    for step in range(PAIRS+1):
        pair = dict(first=NAMES[step % 2])
        for path in (NAMES[step % 2], NAMES[1-step % 2]):
            pair[path], rows = capture(factories[path], prefix, accepted)
            if reference is None:
                reference = rows
            require(reference == rows, "ordered postings differ")
        if step:
            trials.append(pair)
    return dict(**evidence(name, ids, reference), trials=trials)


def run():
    require(all(os.environ.get(v) == "1" for v in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "one thread required")
    meta = fixed()
    compiler = check_output([CXX[0], "-dumpfullversion"], text=True).strip()
    with built() as library:
        cases = [measure(library, name) for name in STREAMS]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(0 < peak < CAP_KIB, "benchmark RSS outside budget")
    return dict(**meta, python=platform.python_version(), numpy=np.__version__,
                compiler=compiler, peak_rss_kib=peak, cases=cases)


if __name__ == "__main__":
    ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    print(encode(run()).decode())
