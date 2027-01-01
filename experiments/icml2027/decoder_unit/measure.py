"""Only the caller's default stream is timed. No distributed operations."""

import os
from time import perf_counter_ns

import torch

from decoder_graph.body import Body
from decoder_graph.check import rng
from decoder_graph.measure import _memory, _reset
from stream_cast.candidate import require
from stream_cast.replay import exact

from .check import _bytes, verify_updates
from .unit import Replay, eager, sample
from .validate import CALLS, CHECKS, CPU, GPU, ORDERS, WARMUPS, policy, summary, verify


def _policy(d):
    require(type(d) is torch.device and torch.get_num_threads() == 1
            and torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled(d.type),
            "one CPU thread, explicit device and ordinary grad mode required")
    if d == torch.device("cpu"):
        return None
    require(d.type == "cuda" and d.index is not None and torch.cuda.is_initialized()
            and torch.cuda.current_device() == d.index
            and torch.cuda.current_stream(d) == torch.cuda.default_stream(d)
            and torch.cuda.get_device_capability(d) == (9, 0)
            and "H100" in torch.cuda.get_device_name(d)
            and torch.cuda.is_bf16_supported(including_emulation=False),
            "select an explicit native BF16 H100 with the default stream")
    flags = dict(
        workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        fill=torch.utils.deterministic.fill_uninitialized_memory,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        tf32=torch.backends.cuda.matmul.allow_tf32,
        gemm=torch.get_float32_matmul_precision(),
    )
    require(flags == policy(), "activate the strict D2 policy before entry")
    return flags


def _window(d, fn, cuts):
    """All copies and output ownership inside the window. No result checks or host reads."""
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    _reset(d)
    origin = perf_counter_ns()
    start.record()
    for i in range(CALLS):
        fn(cuts[i % 2])
    end.record()
    end.synchronize()
    wall = (perf_counter_ns() - origin) / 1e6
    return dict(calls=CALLS, wall_ms_per_unit=wall / CALLS,
                event_ms_per_unit=start.elapsed_time(end) / CALLS, **_memory(d))


def _timed(body, cuts, d):
    def reference(cut):
        return eager(body, cut)

    _reset(d)
    for _ in range(WARMUPS):
        for cut in cuts:
            reference(cut)
    torch.cuda.synchronize(d)
    setup = dict(eager_before_graph=_memory(d), capture_warmups=WARMUPS,
                 paired_warmups=WARMUPS)
    _reset(d)
    start = perf_counter_ns()
    graph = Replay(body, cuts[0])
    torch.cuda.synchronize(d)
    setup["capture"] = dict(wall_ms=(perf_counter_ns() - start) / 1e6, **_memory(d))
    for _ in range(WARMUPS):
        for cut in cuts:
            reference(cut)
            graph(cut)
    implementations = {"eager": reference, "graph": graph}
    pairs = []
    for order in ORDERS:
        pair = dict(order=list(order))
        for name in order:
            pair[name] = _window(d, implementations[name], cuts)
        pairs.append(pair)
    return graph, setup, pairs


def measure(device):
    flags = _policy(device)
    cuda = flags is not None
    before = rng(device)
    mode, size = (GPU, "200m") if cuda else (CPU, "tiny")
    body = Body(size).to(device)
    cuts = tuple(sample(body, i) for i in (0, 1))
    if cuda:
        graph, setup, pairs = _timed(body, cuts, device)
        _reset(device)
    else:
        graph, setup, pairs = Replay(body, cuts[0]), None, []
    output_bytes, norms = verify_updates(body, graph, cuts, size)
    require(flags == _policy(device), "changed stream or policy")
    exact(before, rng(device), "RNG changed")
    params = tuple(body.parameters())
    shape = dict(width=body.width, layers=len(body.body),
                 parameters=sum(t.numel() for t in params), parameter_tensors=len(params),
                 input_bytes=_bytes(cuts[0]), owned_output_bytes=output_bytes,
                 upstream_pitch=cuts[0].upstream.stride(-2))
    report = dict(
        version="decoder-unit-v1", mode=mode, seed=42, shape=shape,
        precision="fp32_masters_uncached_bf16", cuda_policy=flags,
        checks=dict(CHECKS, preclip_norms=norms), setup=setup, paired=pairs,
        summary=summary(pairs) if cuda else None,
        verification_memory=_memory(device) if cuda else None,
    )
    return verify(report, expected_mode=mode)
