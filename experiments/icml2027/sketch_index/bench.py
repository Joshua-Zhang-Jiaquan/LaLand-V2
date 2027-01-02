"""One serial generated 16K smoke measurement. No input files or model."""

from hashlib import sha256
import json
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np

from . import CPP_SHA256, Index, storage


N, TAIL = 16384, 256


def benchmark():
    rng = np.random.default_rng(42)
    ids = rng.integers(0, 248070, size=N, dtype=np.uint32)
    codes = rng.bit_generator.random_raw(N)
    queries = rng.bit_generator.random_raw(TAIL)
    # Mix exact continuations with independent queries.
    ids[-TAIL::2] = ids[:TAIL:2]
    ids[-128:] = ids[:128]
    codes[-TAIL::2] = codes[:TAIL:2]
    queries[::3] = codes[1:TAIL+1:3]

    # Build once and get a scalar witness outside all measured windows.
    with Index(N) as index:
        index.extend(ids[:-TAIL], codes[:-TAIL])
        first, second = [], []
        for word, code, query in zip(ids[-TAIL:], codes[-TAIL:], queries, strict=True):
            first.append(index.first(code))
            second.append(index.second(query))
            index.append(word, code)
    expected = np.stack(first), np.stack(second)
    payload = b"".join(x.astype("<i4", copy=False).tobytes() for x in expected)
    if len(payload) != TAIL * 384:
        raise ValueError("wrong address count")

    def clock():
        return process_time_ns(), perf_counter_ns()

    measured = {}
    for _ in range(9):
        t0 = clock()
        with Index(N) as index:
            t1 = clock()
            index.extend(ids[:-TAIL], codes[:-TAIL])
            t2 = clock()
            rows = index.trace(ids[-TAIL:], codes[-TAIL:], queries)
            t3 = clock()
            if index.position != N or any(
                not np.array_equal(a, b) for a, b in zip(rows, expected, strict=True)
            ):
                raise ValueError("trace differs from scalar queries")
        for name, a, b in (("init", t0, t1), ("prefill", t1, t2), ("trace", t2, t3)):
            for kind, start, stop in zip(("cpu", "wall"), a, b, strict=True):
                measured.setdefault(name + "_" + kind, []).append((stop-start)/1e6)

    return dict(version="sketch-index-generated-v1", synthetic=True, seed=42, repeats=9,
                prefix=N-TAIL, suffix=TAIL, native_bytes=storage(N), output_bytes=len(payload),
                cpp_sha256=CPP_SHA256, address_sha256=sha256(payload).hexdigest(),
                median_ms={name: median(values) for name, values in measured.items()})


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, sort_keys=True, allow_nan=False))
