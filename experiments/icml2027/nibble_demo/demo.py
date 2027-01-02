"""Short, generated-only CPU feasibility comparisons. No input file interface."""

from itertools import cycle, islice
import json
import os
import resource
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np

from rate_archive import codec
from rate_kernel.measure import direct
from . import Engine, Packed


def _fixture(seed):
    rng = np.random.default_rng(seed)
    mean = rng.standard_normal(640, dtype=np.float32)*np.float32(.2)
    slope = np.linspace(.6, 2.6, 640, dtype=np.float32)

    def sample(n):
        x = rng.standard_normal((n, 640), dtype=np.float32)
        x *= slope
        x += mean
        return x

    book = codec.fit(sample(1024))["M"]
    earlier = sample(12288)
    q = sample(258)
    # Include several unusually high scores in addition to independent draws.
    q[2:11] = earlier[151:160]
    codes = codec.encode(book, earlier)
    earlier /= np.float32(np.sqrt(640))
    return book, codes, earlier, q


def _paired(calls, first, repeats):
    expected = [f() for f in calls]
    clocks = {"process": [], "wall": []}
    for start in islice(cycle((first, 1-first)), 6):
        cpu, wall = [0., 0.], [0., 0.]
        for i in (start, 1-start):
            f = calls[i]
            w, p = perf_counter_ns(), process_time_ns()
            outputs = [f() for _ in range(repeats)]
            cpu[i] = (process_time_ns() - p) * 1.e-6 / repeats
            wall[i] = (perf_counter_ns() - w) * 1.e-6 / repeats
            for result in outputs:
                if not np.array_equal(result.view(np.uint32), expected[i].view(np.uint32)):
                    raise ArithmeticError("score changed across identical calls")
            del outputs, result
        clocks["process"].append(cpu)
        clocks["wall"].append(wall)

    def summarize(pairs):
        return dict(dense_ms=median(a for a, _ in pairs),
                    packed_ms=median(b for _, b in pairs),
                    paired_ratio=median(b/a for a, b in pairs),
                    below_1_30=sum(b <= 1.30*a for a, b in pairs))

    return {clock: summarize(v) for clock, v in clocks.items()}, expected


def _trial(engine, seed, first):
    book, codes, scaled, q = _fixture(seed)
    start = process_time_ns()
    packed = Packed(codes)
    record = dict(seed=seed, repack_process_ms=(process_time_ns()-start)*1.e-6,
                  code_bytes=packed.nbytes)
    for name, query, count, order in (("single", q[2:3], 8, first), ("batch", q, 1, 1-first)):
        calls = (lambda: direct(scaled, query), lambda: engine.scores(book, packed, query))
        times, (dense, got) = _paired(calls, order, count)
        reference = codec.scores(book, codes, query)
        err = np.abs(got - reference)
        times.update(peak_reference=float(np.abs(reference).max()),
                     max_error=float(err.max()), mean_error=float(err.mean(dtype=np.float64)),
                     event_argmax_changes=int(np.count_nonzero(
                         got.argmax(axis=1) != reference.argmax(axis=1))),
                     dense_vs_reference_mae=float(np.abs(dense-reference).mean(dtype=np.float64)))
        if name == "single":
            single = got.copy()
        else:
            times["shape_drift"] = float(np.abs(single - got[2:3]).max())
        record[name] = times
    return record


def main():
    if any(os.environ.get(k) != "1" for k in
           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("set each CPU thread count to 1 before Python starts")
    with Engine() as engine:
        trials = [_trial(engine, s, i) for i, s in enumerate((9214, 9241))]
    print(json.dumps(dict(generated=trials,
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
