"""Small generated-only comparison of the two serial projection call shapes."""

import json
import os
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np

from sketch_trial import projection as ref
from . import Transform, eligible


def _sample(apply, rows, calls):
    start_wall, start_cpu = perf_counter_ns(), process_time_ns()
    for _ in range(calls):
        result = apply(rows, suffix=1)
    cpu = process_time_ns() - start_cpu
    wall = perf_counter_ns() - start_wall
    return result, (cpu / calls / 1000, wall / calls / 1000)


def _measure(label, rows, transforms):
    calls = 32 if len(rows) == 1 else 2
    original = transforms[0].apply(rows, suffix=1)
    timings = [[], []]
    for i in range(10):
        for j in (i % 2, 1 - i % 2):
            result, sample = _sample(transforms[j].apply, rows, calls)
            if not all(x.tobytes() == y.tobytes() for x, y in zip(original, result, strict=True)):
                raise RuntimeError("projection mismatch")
            timings[j].append(sample)
    (base, wall), (guard, guard_wall) = [(median(cpu), median(w)) for cpu, w in
                                          (zip(*samples) for samples in timings)]
    return dict(case=label, rows=len(rows), eligible=int(eligible(rows).sum()),
                calls_per_sample=calls, paired_samples=10,
                reference_cpu_us=round(base, 3), guarded_cpu_us=round(guard, 3),
                reference_wall_us=round(wall, 3), guarded_wall_us=round(guard_wall, 3),
                cpu_ratio=round(base / guard, 3))


def run():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.getenv(var) != "1":
            raise RuntimeError("set the CPU thread limits to one before starting Python")
    params = np.zeros(64), np.full(64, 25.), np.zeros(ref.VOCAB)
    transforms = ref.Transform(*params), Transform(*params)
    x = np.random.default_rng(810).standard_normal((256, ref.WIDTH), dtype=np.float32)
    bf16 = (x.view(np.uint32) >> 16).astype(np.uint16)
    mixed = bf16.copy()
    mixed[::8, :2] = [1, 0x3f80]
    wide = bf16.copy()
    wide[:, :2] = [1, 0x3f80]
    cases = (("bf16", bf16), ("fp32", x), ("mixed_bf16", mixed), ("wide_bf16", wide),
             ("bf16", bf16[:1]), ("fp32", x[:1]))
    return [_measure(label, rows, transforms) for label, rows in cases]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
