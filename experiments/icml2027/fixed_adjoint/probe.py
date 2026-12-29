"""CPU-only bitwise and cost comparisons on artificial K/V pages."""

import argparse
from dataclasses import asdict, replace
import gc
import json
from statistics import median
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

import torch
from architecture import build_model, network
from architecture.archive import Pages
from confirmation_training.binding import bind
from joint_adjoint import model, trial
from joint_adjoint.operator import same_bits
from long_audit import sparse_cost
from long_audit.sparse_trial import GroupedPages
from long_probe import kv, schema
from training import execution
from training.train import optimizer

from .archive import CompactPages, PaddedPages, StaticPages
from . import projection
from .selective import SelectivePages


class Select(CompactPages):
    """A deliberately naive negative control. index_select changes the backward kernel."""

    __slots__ = ()

    @staticmethod
    def append(past, x):
        raw = CompactPages(*past) if isinstance(past, Select) else past
        return Select(*CompactPages.append(raw, x))

    def fetch(self, ids):
        b = torch.arange(ids.size(0))[:, None, None]
        offset = 0
        out = None
        for x in self.chunks:
            local = ids - offset
            ok = (local >= 0) & (local < x.size(1))
            target = local.clamp(0, x.size(1) - 1) + b * x.size(1)
            v = x.flatten(0, 1).index_select(0, target.flatten()).reshape(*ids.shape, *x.shape[2:])
            out = torch.where(ok[..., None, None, None], v, 0.0 if out is None else out)
            offset += x.size(1)
        return out


EXACT = dict(
    original=Pages,
    grouped=GroupedPages,
    selective=SelectivePages,
    compact=CompactPages,
    static=StaticPages,
    padded=PaddedPages,
)
METHODS = dict(**EXACT, select=Select)


class Work(kv.Work):
    """Run the frozen workload bytecode with this private archive registry."""

    forward = bind(kv.Work.forward, ARCHIVES=METHODS)


def grid():
    # Keep the rank seed, cut counts, patterns and causal rules of the original
    # eight-case grid. Limit the total size of live VJPs in this CPU diagnostic.
    for i, c in enumerate(schema.GRID):
        yield replace(
            c, dim=min(c.dim, (1 << 19) // (c.batch * c.width * c.heads))
        ), schema.BASE + 257 * i
    # Preserve a full two-head K/V payload with a smaller number of pages.
    yield schema.Case("head64", 8192, segment=1024), schema.BASE + 257 * len(schema.GRID)


def saved_bytes(xs):
    """Physical storage retained after autograd.grad, separate from the observer."""
    blocks = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in xs}
    return dict(
        logical=sum(x.numel() * x.element_size() for x in xs), physical=sum(blocks.values())
    )


def verify_case(c, seed):
    w = Work(c, seed, torch.device("cpu"))
    results = {}
    for name in METHODS:
        row = w.validate(name)
        out, grads = w.pair(name)
        stored = saved_bytes(grads)
        del out, grads
        assert row["sum_invalid_reads"] == row["sum_reference_forward_diff"] == 0
        assert row["sum_forward_diff"] == 0
        if name in EXACT:
            assert row["sum_gradient_diff"] == 0
        results[name] = dict(**row, retained_gradient_bytes=stored)
    return dict(case=asdict(c), seed=seed, results=results)


def measure_case(c, seed):
    w = Work(c, seed, torch.device("cpu"))
    samples = {name: [] for name in METHODS}
    # Seven timing rotations counterbalance method order. Record wall and thread
    # time separately because other workloads can deschedule this CPU thread.
    names = tuple(METHODS)
    for i in range(-1, len(names)):
        for name in names[i:] + names[:i]:
            wall = perf_counter_ns()
            a = thread_time_ns()
            outputs = w.forward(name)
            b = thread_time_ns()
            grads = w.backward(outputs)
            end = thread_time_ns()
            elapsed = perf_counter_ns() - wall
            del outputs, grads
            if i >= 0:
                samples[name].append(
                    dict(forward_ns=b - a, backward_ns=end - b, thread_ns=end - a, wall_ns=elapsed)
                )
    return dict(
        case=asdict(c),
        seed=seed,
        samples=samples,
        medians={
            name: {k: median(r[k] for r in rows) for k in rows[0]} for name, rows in samples.items()
        },
    )


def storage(cuts, pattern):
    expected = None
    rows = {}
    for name, cls in EXACT.items():
        probe, grads = (
            projection.sample(cls, cuts)
            if pattern == "projection"
            else sparse_cost.sample(cls, segments=cuts, style=pattern)
        )
        if expected is None:
            expected = grads
        same_bits(expected, grads)
        rows[name] = dict(**sparse_cost.metrics(probe), retained_gradient_bytes=saved_bytes(grads))
        del probe, grads
    return dict(
        cuts=cuts,
        pattern=pattern,
        one_head=True,
        channels=2 if pattern == "projection" else 1,
        results=rows,
    )


class Adapter:
    def __init__(self, cls):
        self.cls = cls
        self.calls = 0

    def append(self, past, x):
        if x.device.type != "cpu":
            raise ValueError("CPU only")
        if trial.kv_payload(x):
            self.calls += 1
            return self.cls.append(past, x)
        return Pages.append(past, x)


def replay(arm, blocks=6, group=2, dtype=torch.bfloat16):
    """Use the original small model checks with only the K/V archive supplied externally."""
    cfg = model.config(arm)

    def build():
        return build_model(cfg)

    def run(net, opt, step, trace=None):
        # The harness's own archive override stays off for every call.
        return model.update(net, opt, step, "native", dtype, blocks, group, 32, trace)

    assert blocks > group
    details = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(478)
        student = build()
        opt = optimizer(student, False)
        save = run(student, opt, 1)["after"]
        reference = run(student, opt, 2)
        traced_reference = run(*model.restore(build, save), 2, execution.Trace(torch.device("cpu")))
        for name in ("compact", "static", "padded", "selective"):
            adapter = Adapter(EXACT[name])
            with patch.object(network, "archive", trial._Archive(adapter)):
                clean = run(*model.restore(build, save), 2)
                traced = run(*model.restore(build, save), 2, execution.Trace(torch.device("cpu")))
            assert adapter.calls >= 8 * blocks
            details[name] = dict(
                calls=adapter.calls,
                checked=same_bits(reference, clean),
                traced_checked=same_bits(traced_reference, traced),
                trace_rounding=model.trace_delta(clean, traced),
            )
            assert details[name]["trace_rounding"] == model.trace_delta(reference, traced_reference)
    return dict(arm=arm, blocks=blocks, group=group, dtype=str(dtype), checks=details)


def generate(task):
    if task == "storage":
        for n, pattern in (
            (16, "random"),
            (128, "random"),
            (128, "repeat"),
            (128, "empty"),
            (16, "projection"),
            (128, "projection"),
        ):
            yield storage(n, pattern)
    elif task == "model":
        for arm in ("additive", "lexical", "indexed"):
            yield replay(arm)
        yield replay("additive", 17, 16)
    else:
        for c, seed in grid():
            yield (verify_case if task == "check" else measure_case)(c, seed)
            gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("check", "storage", "time", "model"))
    args = parser.parse_args()
    if not __debug__ or torch.get_num_threads() != 1:
        raise RuntimeError("assertions and one CPU thread required")
    rows = list(generate(args.task))
    print(
        json.dumps(
            dict(experiment=args.task, device="cpu", threads=1, torch=torch.__version__, rows=rows),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
