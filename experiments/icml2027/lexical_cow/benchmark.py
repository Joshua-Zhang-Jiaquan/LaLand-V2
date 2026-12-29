"""One-thread CPU microbenchmark of lookups and two-page writes only."""

import argparse
import json
from unittest.mock import patch
from statistics import median
from time import perf_counter_ns

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from architecture import lexical
from . import index
from .index import PERIOD, Snapshot
from .replay import check, fixture
from .striped import Striped, STEP


def storage(t):
    return t.untyped_storage().data_ptr()


class Payload(TorchDispatchMode):
    """Count observable new output storage relative to the inputs of each operator."""

    def __init__(self):
        super().__init__()
        self.produced = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        borrowed = {storage(t) for t in tree_leaves((args, kwargs)) if torch.is_tensor(t)}
        for out in tree_leaves(result):
            if torch.is_tensor(out) and storage(out) not in borrowed:
                self.produced += out.untyped_storage().nbytes()
                borrowed.add(storage(out))
        return result


def step(kind, prior, codes, new, offset):
    if kind == "native":
        ranked = prior[..., 1:].gather(1, codes[..., None].expand(-1, -1, 2))
        _, current = lexical._append(new, offset, prior, False)
        return ranked, current
    if kind in ("buffered", "striped"):
        return prior.read(codes)[..., 1:], prior.append(new)
    raise ValueError("unknown implementation")


def inputs(count):
    pages = fixture(count + 4)
    _, base = lexical._append(pages[:, :8], 0, None, False)
    items = []
    for i in range(8, pages.size(1), 2):
        items.append((lexical._buckets(pages[:, i - 1]), pages[:, i : i + 2], i))
    return base, items


def sample(kind, base, items, trace=False):
    prior = (
        base
        if kind == "native"
        else (Striped if kind == "striped" else Snapshot).import_dense(base, 8)
    )
    observations = []
    rows = []
    payload = []
    for args in items:
        if trace:
            with Payload() as traffic:
                ranked, prior = step(kind, prior, *args)
            payload.append(traffic.produced)
        else:
            begin = perf_counter_ns()
            ranked, prior = step(kind, prior, *args)
            observations.append(perf_counter_ns() - begin)
        rows.append(ranked)
    last = prior if kind == "native" else prior.dense()
    return observations, payload, torch.stack(rows), last


def verify(a, b):
    check(torch.equal(a[2], b[2]), "unequal lookups")
    check(torch.equal(a[3], b[3]), "unequal final table")


def summary(rows, alignment):
    ordered = sorted(rows)
    compact = rows[alignment - 1 :: alignment]
    n = len(rows)
    return dict(
        count=n,
        p50_ns=median(rows),
        p99_ns=ordered[(99 * n + 99) // 100 - 1],
        compact_aligned_p50_ns=median(compact),
        mean_ns=round(sum(rows) / n),
    )


@torch.inference_mode()
def benchmark(striped=False):
    base, items = inputs(8 * PERIOD)
    methods = ("native", "striped" if striped else "buffered")
    # No dispatch observer within the timed sections.
    native, buffered = (sample(kind, base, items[:PERIOD], True) for kind in methods)
    verify(native, buffered)
    logical = {}
    for kind, row in zip(methods, (native, buffered), strict=True):
        logical[kind] = dict(
            one_cycle_observed_bytes=sum(row[1]), last_step_observed_bytes=row[1][-1]
        )
    timings = {kind: [] for kind in methods}
    means = {kind: [] for kind in methods}
    for repeat in range(7):
        order = methods if repeat % 2 == 0 else methods[::-1]
        samples = {kind: sample(kind, base, items) for kind in order}
        verify(*samples.values())
        if not repeat:
            continue
        for kind, data in samples.items():
            timings[kind].extend(data[0])
            means[kind].append(round(sum(data[0]) / len(items)))
    return dict(
        batch=1,
        blocks=len(items),
        period=PERIOD,
        threads=torch.get_num_threads(),
        torch_version=str(torch.__version__),
        warmups=1,
        repetitions=6,
        logical=logical,
        measurements={
            kind: dict(summary(times, STEP if striped else PERIOD), repetition_means_ns=means[kind])
            for kind, times in timings.items()
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--search-reference", action="store_true")
    group.add_argument("--striped", action="store_true")
    args = parser.parse_args()
    if args.search_reference:
        with patch.object(index, "_compact", index._compact_search):
            result = benchmark()
    else:
        result = benchmark(args.striped)
    print(json.dumps(result, sort_keys=True, indent=2))
