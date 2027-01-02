"""Balanced within-host CPU and wall clocks for the earlier-key score operation."""

from contextlib import contextmanager
import gc
from itertools import permutations
import time

import numpy as np

from rate_archive import codec
from short_report_262 import require

PATHS = ("Q", "Python", "Compiled")
ORDERS = tuple(permutations(PATHS))
SHAPES = ("single", "batch")
REPEATS = {"single": 8, "batch": 1}
HISTORIES = (0, 1, 2, 3, 60, 61, 62, 63)


def schedule(index, mode):
    require(type(index) is int and index in HISTORIES and mode in SHAPES, "wrong case")
    offset = (index+SHAPES.index(mode)) % len(ORDERS)
    return ORDERS[offset:] + ORDERS[:offset]


@contextmanager
def steady():
    was = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


def direct(scaled, q):
    """Warm dense comparator. Earlier elements are already divided by sqrt(640)."""
    return (q/np.float32(np.sqrt(640))) @ scaled.T


def _compare(got, expected):
    require(type(got) is np.ndarray and got.shape == expected.shape
            and got.dtype == expected.dtype == np.float32
            and np.isfinite(got).all() and got.tobytes() == expected.tobytes(),
            "score changes across implementations or repetitions")


def measure(calls, expected, index, mode):
    orders, repeats = schedule(index, mode), REPEATS[mode]
    require(tuple(calls) == tuple(expected) == PATHS, "changed methods")
    for name in PATHS:
        _compare(calls[name](), expected[name])
    cases = []
    for seq in orders:
        group = {}
        with steady():
            for name in seq:
                fn = calls[name]
                w = time.perf_counter_ns()
                p = time.process_time_ns()
                output = [fn() for _ in range(repeats)]
                cpu = time.process_time_ns()-p
                wall = time.perf_counter_ns()-w
                require(cpu > 0 and wall > 0, "invalid duration")
                for z in output:
                    _compare(z, expected[name])
                del output, z
                group[name] = (cpu, wall)
        cases.append(group)
    return cases


def observe(engine, book, codes, earlier, queries, anchor, index):
    """Inputs are pre-verified by the caller. No labels or neural predictions enter."""
    def matrix(x, n):
        return (type(x) is np.ndarray and x.dtype == np.float32 and x.shape == (n, 640)
                and np.isfinite(x).all())

    require(matrix(earlier, 12288) and matrix(queries, 258) and book.name == "M"
            and type(codes) is np.ndarray and codes.shape == (12288, 160)
            and codes.dtype == np.uint8, "wrong archive or query")
    scaled = earlier / np.float32(np.sqrt(640))
    exact = direct(scaled, queries)
    _compare(exact, anchor)
    elapsed = {}
    for kind, q in zip(SHAPES, (queries[2:3], queries), strict=True):
        q_ref = direct(scaled, q)
        if kind == "single":
            error = float(np.max(np.abs(q_ref - exact[2:3])))
            require(error <= .000002, "single-query reference discrepancy")
        else:
            _compare(q_ref, anchor)
        frozen = codec.scores(book, codes, q)
        calls = {"Q": lambda: direct(scaled, q),
                 "Python": lambda: codec.scores(book, codes, q),
                 "Compiled": lambda: engine.scores(book, codes, q)}
        expected = dict(Q=q_ref, Python=frozen, Compiled=frozen)
        elapsed[kind] = measure(calls, expected, index, kind)
        del frozen, expected, q_ref
    return elapsed, error
