"""Small generated CPU comparison. Never reads trained weights, outcomes or text."""

import json
import os
from statistics import median
from time import process_time_ns

import numpy as np

import sketch_stream as original
from sketch_trial.projection import require
from . import replay, warm
from .tests.fixtures import compact, wide


def _check(measured, ref):
    require(measured.work == ref.work and not measured.steps, "work drift")
    for field in ("pred", "hit", "nll", "clipped"):
        x, y = getattr(measured, field), getattr(ref, field)
        require(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(),
                "different retained and timed output")


def _time(fn, args, reference):
    phases = []
    ticks = []
    def mark(name):
        phases.append(name)
        ticks.append(process_time_ns())

    start = process_time_ns()
    result = fn(*args, mark=mark, retain=False)
    end = process_time_ns()
    _check(result, reference)
    names = original.PHASES
    require(phases == list(names[:2]) + [names[2]] * 15 + list(names[3:5])
            + list(names[5:-1]) * 256 + ["release"], "phase order drift")
    previous = start
    durations = dict.fromkeys((*names, "return"), 0)
    for name, tick in zip(phases + ["return"], ticks + [end], strict=True):
        require(tick >= previous, "nonmonotonic CPU clock")
        durations[name] += tick - previous
        previous = tick
    require(sum(durations.values()) == end - start > 0, "unreconciled clock")
    return end - start, durations


def _compare(args):
    # Untimed compilation, warm-up, retained parity and independent bulk checks.
    reference = original.replay(*args)
    checked = replay(*args)
    proof = original.verify(checked, *args)
    del checked
    methods = dict(original=original.replay, fast=replay)
    times = {k: [] for k in methods}
    parts = {k: [] for k in methods}
    for fn in methods.values():
        _check(fn(*args, retain=False), reference)
    for j in range(4):
        for k in (("original", "fast") if j % 2 == 0 else ("fast", "original")):
            duration, phases = _time(methods[k], args, reference)
            times[k].append(duration)
            parts[k].append(phases)
    means = {k: sum(dt) / len(dt) / 1.e6 for k, dt in times.items()}
    phase_ms = {k: {name: sum(p[name] for p in group) / len(group) / 1.e6
                    for name in group[0]} for k, group in parts.items()}
    return dict(work=reference.work, verification=proof, pairs=len(times["fast"]),
                mean_cpu_ms=means, mean_phase_ms=phase_ms,
                ratio_of_totals=means["original"] / means["fast"],
                median_paired_ratio=median(x / y for x, y in
                                           zip(times["original"], times["fast"], strict=True)))


def generated_benchmark():
    require(len(os.listdir("/proc/self/task")) == 1, "use one CPU thread")
    warm()
    cases = {fixture.__name__: _compare(fixture()) for fixture in (compact, wide)}
    require(len(os.listdir("/proc/self/task")) == 1, "additional CPU threads")
    # An exec can inherit an earlier program's ru_maxrss. Report this address
    # space's own high-water marks, including warm-up and untimed verification.
    with open("/proc/self/status", encoding="ascii") as handle:
        peaks = {line.split()[0]: int(line.split()[1]) for line in handle
                 if line.startswith(("VmHWM:", "VmPeak:"))}
    return dict(numpy=np.__version__, clock="process_time_ns", generated_only=True,
                max_rss_kib=peaks["VmHWM:"], max_virtual_kib=peaks["VmPeak:"], cases=cases)


if __name__ == "__main__":
    print(json.dumps(generated_benchmark(), sort_keys=True, indent=2, allow_nan=False))
