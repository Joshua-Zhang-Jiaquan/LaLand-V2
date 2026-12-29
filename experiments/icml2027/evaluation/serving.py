"""Synchronized serving cells and separate replay accounting on an approved worker."""

from contextlib import contextmanager
import hashlib
import math
import resource
import sys
import time

import numpy as np
import torch

from data import check
from . import inference
from .development import CAPS
from .long_context import digest, is_hash

VERSION = "fixed-block-serving-v1"


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@contextmanager
def _energy(device):
    """Optional NVML board energy in joules, bound to this worker's logical UUID."""
    if device.type != "cuda":
        yield None
        return
    try:
        import pynvml as nv
    except ImportError:
        yield None
        return
    initialized = False
    try:
        try:
            nv.nvmlInit()
            initialized = True
            handle = nv.nvmlDeviceGetHandleByUUID(
                str(torch.cuda.get_device_properties(device).uuid)
            )

            def counter():
                try:
                    return nv.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000
                except (nv.NVMLError, AttributeError):
                    return None

        except (nv.NVMLError, AttributeError, RuntimeError):
            counter = None
        yield counter
    finally:
        if initialized:
            nv.nvmlShutdown()


def _tensor_identity(x):
    a = (
        x.detach()
        .to(device="cpu", dtype=torch.int64)
        .contiguous()
        .numpy()
        .astype("<i8", copy=False)
    )
    return hashlib.sha256(a).hexdigest()


def _serving_call(m, prompt, seeds, limit, energy):
    device = prompt.device
    before = energy() if energy else None
    begin = _clock(device)
    ctx = inference.prefill(m, prompt, seeds)
    prefilled = _clock(device)
    first = []
    generated, ended, physical = inference.generate(
        m, ctx, limit, first_block=lambda: first.append(_clock(device))
    )
    end = _clock(device)
    after = energy() if energy else None
    check(
        not any(ended)
        and all(len(row) == limit for row in generated)
        and physical == len(generated) * limit
        and len(first) == 1,
        "unexpected generated window",
    )
    joules = after - before if before is not None and after is not None and after > before else None
    metrics = dict(
        request_seconds=end - begin,
        ttft=first[0] - begin,
        prompt_seconds=prefilled - begin,
        generation_seconds=end - prefilled,
        board_joules=joules,
        board_watts=joules / (end - begin) if joules is not None else None,
    )
    return generated, metrics


def _quantiles(values):
    check(all(math.isfinite(v) and v >= 0 for v in values), "invalid timing")
    p50, p95 = np.quantile(values, [0.50, 0.95])
    return dict(p50=float(p50), p95=float(p95))


def summary(samples, batch, limit, correct, accelerator):
    result = {}
    for k in (
        "full_prefill_seconds",
        "request_seconds",
        "ttft",
        "prompt_seconds",
        "generation_seconds",
        "board_joules",
        "board_watts",
    ):
        values = [r[k] for r in samples]
        result[k] = _quantiles(values) if all(v is not None for v in values) else None
    check(
        all(
            r["request_seconds"] >= r["ttft"] >= r["prompt_seconds"] > 0
            and r["generation_seconds"] > 0
            and r["full_prefill_seconds"] > 0
            for r in samples
        ),
        "inconsistent timers",
    )
    seconds = sum(r["request_seconds"] for r in samples)
    generation = sum(r["generation_seconds"] for r in samples)
    total = batch * limit * len(samples)
    result.update(
        gpu_seconds_per_token=seconds / total if accelerator else None,
        generation_gpu_seconds_per_token=generation / total if accelerator else None,
        gpu_seconds_per_correct=(
            seconds / (correct * len(samples)) if accelerator and correct else None
        ),
        correct_per_batch=correct,
    )
    return result


def _meter(m, prompt, seeds, limit, expected):
    try:
        from controls.meter import instrument
    except ModuleNotFoundError as e:
        if e.name not in ("controls", "controls.meter"):
            raise
        return None
    meter = {}
    wrapper = instrument(m, meter)
    result, _ = _serving_call(wrapper, prompt, seeds, limit, None)
    check(result == expected, "instrumented replay changed predictions")
    check(all(math.isfinite(v) and v >= 0 for v in meter.values()), "invalid meter")
    return meter


@torch.inference_mode()
def measure(m, full, *, checkpoint, limit=256, warmups=1, repeats=5, seed=42, references=None):
    """Measure one batch and span. Full prefill and served requests are distinct passes.

    The deployed request has width span - limit, so generation always ends inside
    the model cap. Only the final scoring step can read any expected answers.
    """
    inference._check_ids(m, full)
    batch, n = full.shape
    check(
        batch in (1, 8)
        and limit % 32 == n % 32 == 0
        and 32 <= limit < n <= m.cfg.max_seq
        and type(warmups) is int
        and warmups >= 1
        and type(repeats) is int
        and repeats >= 1
        and is_hash(checkpoint)
        and type(seed) is int
        and seed >= 0,
        "invalid serving cell",
    )
    device = full.device
    cuda = device.type == "cuda"
    check(device.type in ("cpu", "cuda"), "unsupported device")
    prompt = full[:, :-limit]
    seeds = tuple((seed + i * 1000003) % 2**32 for i in range(batch))
    observations = []
    expected = None
    with (
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda, cache_enabled=False),
        _energy(device) as energy,
    ):
        for i in range(warmups + repeats):
            if i == warmups and cuda:
                torch.cuda.reset_peak_memory_stats(device)
            begin = _clock(device)
            state = inference._commit(m, full, None, seeds)
            prefilled = _clock(device)
            del state
            generated, row = _serving_call(m, prompt, seeds, limit, energy)
            if expected is None:
                expected = generated
            check(generated == expected, "nondeterministic replay")
            if i >= warmups:
                observations.append(dict(**row, full_prefill_seconds=prefilled - begin))
        allocated = torch.cuda.max_memory_allocated(device) if cuda else None
        reserved = torch.cuda.max_memory_reserved(device) if cuda else None
        meter = _meter(m, prompt, seeds, limit, expected)
    correct = None
    target = None
    if references is not None:
        inference._check_ids(m, references)
        check(len(references) == batch and references.size(1) <= limit, "unmatched answers")
        target = _tensor_identity(references)
        correct = sum(
            row[: len(answer)] == answer
            for row, answer in zip(expected, references.tolist(), strict=True)
        )
    workload = digest(
        dict(
            version=VERSION,
            full=_tensor_identity(full),
            target=target,
            batch=batch,
            span=n,
            limit=limit,
            seeds=seeds,
            warmups=warmups,
            repeats=repeats,
        )
    )
    info = dict(
        device=torch.cuda.get_device_name(device) if cuda else "cpu",
        precision="bf16" if cuda else "fp32",
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpus=int(cuda),
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    return dict(
        version=VERSION,
        checkpoint=checkpoint,
        hardware=info,
        workload=workload,
        batch=batch,
        span=n,
        request_tokens=n - limit,
        output_tokens=limit,
        warmups=warmups,
        repeats=repeats,
        samples=observations,
        summary=summary(observations, batch, limit, correct, cuda),
        peak_allocated_bytes=allocated,
        peak_reserved_bytes=reserved,
        process_peak_rss_bytes=rss,
        meter=meter,
        output_sha256=digest(expected),
    )


def _index(cells, checkpoint):
    index = {(c["span"], c["batch"]): c for c in cells}
    check(
        len(index) == len(cells) and set(index) == {(n, b) for n in CAPS for b in (1, 8)},
        "incomplete serving grid",
    )
    for c in cells:
        info = c["hardware"]
        check(info == cells[0]["hardware"], "mixed serving hardware")
        check(
            c["version"] == VERSION
            and c["checkpoint"] == checkpoint
            and is_hash(c["workload"])
            and info["gpus"] == 1
            and "H100" in info["device"]
            and info["precision"] == "bf16"
            and c["output_tokens"] == 256
            and c["request_tokens"] + 256 == c["span"]
            and c["warmups"] >= 1
            and len(c["samples"]) == c["repeats"] >= 1,
            "invalid H100 timing cell",
        )
        recomputed = summary(c["samples"], c["batch"], 256, c["summary"]["correct_per_batch"], True)
        check(recomputed == c["summary"], "timing summary mismatch")
    return index


def compare(candidate, control, *, candidate_sha256, control_sha256):
    """Compare the locked efficient control across every batch and span."""
    check(
        is_hash(candidate_sha256)
        and is_hash(control_sha256)
        and candidate_sha256 != control_sha256,
        "distinct frozen models required",
    )
    a, b = _index(candidate, candidate_sha256), _index(control, control_sha256)
    rows = []
    powers = {}
    for batch in (1, 8):
        times = [[], []]
        for n in CAPS:
            x, y = a[n, batch], b[n, batch]
            check(
                all(x[k] == y[k] for k in ("workload", "warmups", "repeats", "hardware")),
                "mismatched serving cells",
            )
            for i, cell in enumerate((x, y)):
                times[i].append(cell["summary"]["full_prefill_seconds"]["p50"])
            p, q = x["summary"], y["summary"]
            full = p["gpu_seconds_per_token"] / q["gpu_seconds_per_token"]
            rows.append(
                dict(
                    span=n,
                    batch=batch,
                    elapsed_ratio=full,
                    generation_ratio=p["generation_gpu_seconds_per_token"]
                    / q["generation_gpu_seconds_per_token"],
                    ttft_ratio=p["ttft"]["p50"] / q["ttft"]["p50"],
                    p95_ratio=p["request_seconds"]["p95"] / q["request_seconds"]["p95"],
                    within_serving_budget=full <= 1.30 + 1e-12,
                )
            )
        slopes = [float(np.polyfit(np.log(CAPS), np.log(t), 1)[0]) for t in times]
        powers[str(batch)] = dict(
            candidate=slopes[0], control=slopes[1], at_target=slopes[0] <= 1.2 + 1e-12
        )
    return dict(
        candidate=candidate_sha256,
        control=control_sha256,
        cells=rows,
        within_serving_budget=all(r["within_serving_budget"] for r in rows),
        prefill_exponents=powers,
        complete_meter=all(c["meter"] is not None for c in [*candidate, *control]),
        power_available=all(
            c["summary"]["board_watts"] is not None for c in [*candidate, *control]
        ),
    )
