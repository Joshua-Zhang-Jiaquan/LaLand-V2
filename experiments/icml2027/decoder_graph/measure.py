"""Single-process generated benchmark. No data, launcher or trainer integration."""

import math
from statistics import median
from time import perf_counter_ns

import torch

from stream_cast.candidate import require
from stream_cast.replay import exact
from .body import Body, Replay, fixture, vjp
from .check import rng, verify


def _memory(d):
    return dict(
        peak_allocated_bytes=torch.cuda.max_memory_allocated(d),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(d),
        live_allocated_bytes=torch.cuda.memory_allocated(d),
        live_reserved_bytes=torch.cuda.memory_reserved(d),
    )


def _reset(d):
    torch.cuda.synchronize(d)
    torch.cuda.reset_peak_memory_stats(d)


def _window(fn, cases, repeats):
    """Time the complete A, B sequence including refresh, dispatch and output ownership."""
    d = cases[0].x.device
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()  # Materialize event handles before the measured interval.
    _reset(d)
    t0 = perf_counter_ns()
    start.record()
    for _ in range(repeats):
        for case in cases:
            fn(case)
    end.record()
    end.synchronize()
    wall = (perf_counter_ns() - t0) / 1e6
    elapsed = start.elapsed_time(end)
    require(all(math.isfinite(x) and x > 0 for x in (elapsed, wall)), "invalid timing")
    return dict(
        calls=len(cases) * repeats,
        event_ms_per_call=elapsed / (len(cases) * repeats),
        wall_ms_per_call=wall / (len(cases) * repeats),
        **_memory(d),
    )


def _paired(eager, graph, cases, pairs, repeats):
    for _ in range(3):
        for case in cases:
            eager(case)
            graph(case)
    results = []
    for i in range(pairs):
        order = ("graph", "eager") if i % 2 else ("eager", "graph")
        pair = dict(order=list(order))
        for mode in order:
            pair[mode] = _window(graph if mode == "graph" else eager, cases, repeats)
        results.append(pair)
    ratios = {
        k: median(p["eager"][k] / p["graph"][k] for p in results)
        for k in ("wall_ms_per_call", "event_ms_per_call")
    }
    return dict(samples=results, median_eager_over_graph=ratios)


def _run(d, size, pairs, repeats):
    body = Body(size).to(d).train()
    cases = tuple(fixture(body, i) for i in (0, 1))
    before = rng(d)
    info = dict(
        version=1,
        synthetic=True,
        approved=False,
        size=size,
        device=d.type,
        torch=str(torch.__version__),
        width=body.width,
        layers=len(body.body),
        parameters=sum(p.numel() for p in body.parameters()),
        seed=42,
        input_bytes=sum(t.numel() * t.element_size() for t in cases[0]),
    )

    def eager(cut):
        return vjp(body, cut)

    if d.type == "cpu":
        candidate = Replay(body, cases[0])
        info["mode"] = "cpu_buffer_simulation"
    else:
        info.update(
            mode="cuda_graph",
            hardware=torch.cuda.get_device_name(d),
            cuda=str(torch.version.cuda),
            capability=list(torch.cuda.get_device_capability(d)),
            allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        )
        _reset(d)
        for _ in range(3):
            for cut in cases:
                eager(cut)
        torch.cuda.synchronize(d)
        info["eager_before_graph"] = _memory(d)
        _reset(d)
        start = perf_counter_ns()
        candidate = Replay(body, cases[0])
        torch.cuda.synchronize(d)
        info["setup"] = dict(wall_ms=(perf_counter_ns() - start) / 1e6, **_memory(d))
        info["paired"] = _paired(eager, candidate, cases, pairs, repeats)
        _reset(d)
    info["owned_output_bytes"] = sum(
        t.numel() * t.element_size() for t in candidate.output
    )
    info["checks"] = verify(body, candidate, cases)
    if d.type == "cuda":
        torch.cuda.synchronize(d)
        info["verification_memory"] = _memory(d)
    exact(before, rng(d), "RNG changed in setup, replay or verification")
    return info


def run(*, size="tiny", cuda_index=None, pairs=4, repeats=2):
    """Default to the CPU buffer check. GPU selection must be explicit."""
    require(
        size in ("tiny", "200m")
        and torch.get_num_threads() == 1
        and type(pairs) is int
        and 2 <= pairs <= 32
        and pairs % 2 == 0
        and type(repeats) is int
        and 1 <= repeats <= 32,
        "expected one CPU thread, even pairs and positive repetitions",
    )
    if cuda_index is None:
        require(size == "tiny", "the CPU check uses only the tiny fixture")
        return _run(torch.device("cpu"), size, pairs, repeats)
    require(
        type(cuda_index) is int and cuda_index >= 0, "explicit CUDA device required"
    )
    d = torch.device("cuda", cuda_index)
    with torch.cuda.device(d):
        require(
            torch.cuda.is_bf16_supported(including_emulation=False)
            and (
                size == "tiny"
                or (
                    torch.cuda.get_device_capability(d) == (9, 0)
                    and "H100" in torch.cuda.get_device_name(d)
                )
            ),
            "expected native BF16 and H100 for the full shape",
        )
        stream = torch.cuda.Stream(device=d)
        with torch.cuda.stream(stream):
            return _run(d, size, pairs, repeats)
