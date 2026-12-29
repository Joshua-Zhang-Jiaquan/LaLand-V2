"""One sampled training update, without tracing the 100 timing updates.

ATen matrix products use two FLOPs per multiply-accumulate. The arithmetic
model is logical, not a hardware instruction counter. Keep nonlinear calls
and unsupported operators separate from both matrix and scalar estimates.
"""

import resource
import time
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext

import torch
from data import check, read, save, sha
from torch.utils._python_dispatch import TorchDispatchMode

from .attention import fused_work

VERSION = "icml2027-execution-v2"
MATRIX = {"mm", "bmm", "addmm", "baddbmm", "mv", "addmv", "dot", "_scaled_mm"}
SPECIAL = {
    "sin",
    "cos",
    "rsqrt",
    "sqrt",
    "exp",
    "log",
    "exp2",
    "log2",
    "expm1",
    "log1p",
    "erfinv",
    "tanh",
    "sigmoid",
    "pow",
    "reciprocal",
}
SIMPLE = {"add", "sub", "rsub", "mul", "div", "neg", "abs"}
# No FLOPs assigned to movement, comparisons, tensor creation or routing indices.
NON_ARITHMETIC = set(
    """
_to_copy _unsafe_view alias arange as_strided as_strided_scatter bitwise_and bitwise_or
cat clamp clamp_max clamp_min clone constant_pad_nd contiguous copy detach diagonal
embedding empty empty_like empty_strided expand expand_as fill flip full full_like
gather index index_select lift_fresh masked_fill masked_select max maximum min minimum
narrow new_empty new_empty_strided new_full new_ones new_zeros ones ones_like permute
rand randn rand_like randn_like randint randperm random repeat repeat_interleave reshape
resize roll scalar_tensor scatter select select_backward slice slice_backward slice_scatter
sort split split_with_sizes squeeze stack t topk transpose triu tril unbind unfold unsqueeze
unsqueeze_copy view view_as_real view_as_complex where zero zeros zeros_like
""".split()
)
FIELDS = (
    "calls",
    "matrix_flops",
    "scalar_flops_estimate",
    "nonlinear_calls",
    "unmodeled_float_outputs",
    "fused_attention_rectangle_flops",
    "fused_causal_savings_estimate",
)


def count_op(name, args, kw, out):
    """Return matrix FLOPs, scalar estimate, special calls, unmodeled FP outputs."""
    if not torch.is_tensor(out) or not out.dtype.is_floating_point:
        return (0, 0, 0, 0)
    n = out.numel()
    if name in MATRIX:
        bias = name in ("addmm", "addmv", "baddbmm")
        k = args[1 if bias else 0].size(-1)
        extra = n * (int(bias and kw.get("beta", 1) != 0) + int(kw.get("alpha", 1) != 1))
        return 2 * n * k, extra, 0, 0
    if name in NON_ARITHMETIC:
        return 0, 0, 0, 0
    if name in SIMPLE:
        return 0, n * (1 + int(kw.get("alpha", 1) != 1)), 0, 0
    if name in SPECIAL:
        return 0, 0, n, 0
    if name == "addcmul" or name == "addcdiv":
        return 0, n * (2 + int(kw.get("value", 1) != 1)), 0, 0
    if name in ("sum", "mean", "prod", "logsumexp", "linalg_vector_norm"):
        m = args[0].numel()
        if not m:
            return 0, 0, 0, 0
        if name == "linalg_vector_norm":
            if (args[1] if len(args) > 1 else kw.get("ord", 2)) != 2:
                return 0, 0, 0, n
            return 0, 2 * m - n, n, 0
        if name == "logsumexp":
            return 0, 2 * m, m + n, 0
        return 0, m if name == "mean" else m - n, 0, 0
    if name in ("cumsum", "cumprod"):
        length = args[0].size(args[1])
        return 0, (n - n // length if length else 0), 0, 0
    if name in ("_softmax", "_log_softmax", "_softmax_backward_data", "_log_softmax_backward_data"):
        backward = name.endswith("backward_data")
        dim = args[2 if backward else 1]
        size = out.size(dim)
        rows = n // size if size else 0
        if backward:
            return (
                (0, 4 * n - rows, 0, 0)
                if name == "_softmax_backward_data"
                else (0, 3 * n - rows, n, 0)
            )
        return 0, 3 * n - rows, (n + rows if name == "_log_softmax" else n), 0
    if name in ("silu", "silu_backward"):
        return 0, (5 * n if name == "silu_backward" else n), n, 0
    if name in ("tanh_backward", "sigmoid_backward"):
        return 0, 3 * n, 0, 0
    if name == "logaddexp":
        return 0, 2 * n, 2 * n, 0
    if name in ("scatter_add", "index_add"):
        return 0, args[3].numel(), 0, 0
    if name == "index_put":
        accum = args[3] if len(args) > 3 else kw.get("accumulate", False)
        return 0, args[2].numel() if accum else 0, 0, 0
    if name == "embedding_dense_backward":
        return 0, args[0].numel(), 0, 0
    if name == "nll_loss_backward":
        return 0, args[2].numel(), 0, 0
    return 0, 0, 0, n


def log_op(table, key, matrix=0, scalar=0, special=0, unknown=0, rectangle=0, savings=0):
    row = table.setdefault(key, Counter())
    row["calls"] += 1
    for label, value in zip(
        FIELDS[1:], (matrix, scalar, special, unknown, rectangle, savings), strict=True
    ):
        if value:
            row[label] += value


class Ops(TorchDispatchMode):
    """Collect shapes and numeric counts only. Never keep an activation or example ID."""

    def __init__(self, table, phase):
        super().__init__()
        self.table = table
        self.phase = phase

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        result = func(*args, **kw)
        key = func._schema.name.replace("::", ".")
        name = key.split(".")[-1].removesuffix("_")
        phase = self.phase
        # Checkpoint recomputation runs with grad enabled inside backward. No-grad
        # work in this region stays in the backward total to avoid double counting.
        if phase == "backward" and torch.is_grad_enabled():
            phase = "backward_grad_enabled"
        if name in MATRIX:
            key += "." + str(args[0].dtype).removeprefix("torch.")
        fused = fused_work(func, name, args, kw) if "attention" in name else None
        if fused is not None:
            counts, mask, dtype = fused
            key += "." + mask + "." + dtype
        elif name == "_foreach_norm":
            lens = [p.numel() for p in args[0] if p.numel()]
            counts = (0, 2 * sum(lens) - len(lens), len(lens), 0)
        elif name == "_foreach_mul":
            counts = (0, sum(p.numel() for p in args[0]), 0, 0)
        elif name == "nll_loss_forward" and len(args) >= 4 and args[2] is None and args[3] == 0:
            counts = (0, args[1].numel(), 0, 0)
        elif isinstance(result, (list, tuple)):
            # Outputs of view-like ops are free. Other multiple-output operators
            # are disclosed as unmodeled instead of guessing their internals.
            missing = (
                0
                if name in NON_ARITHMETIC
                else sum(
                    x.numel() for x in result if torch.is_tensor(x) and x.dtype.is_floating_point
                )
            )
            counts = (0, 0, 0, missing)
        else:
            counts = count_op(name, args, kw, result)
        log_op(self.table[phase], key, *counts)
        return result


def _bytes(parameters):
    return sum(t.numel() * t.element_size() for t in parameters if torch.is_tensor(t))


def logical_bytes(net, opt, teacher):
    return dict(
        parameters=_bytes(net.parameters()),
        buffers=_bytes(net.buffers()),
        gradients=_bytes(p.grad for p in net.parameters()),
        optimizer=_bytes(x for st in opt.state.values() for x in st.values()),
        teacher=(
            _bytes(teacher.parameters()) + _bytes(teacher.buffers()) if teacher is not None else 0
        ),
    )


def section(trace, phase):
    return trace.section(phase) if trace is not None else nullcontext()


class Trace:
    """The traced copy is discarded and checked against a clean execution."""

    def __init__(self, device):
        self.device = device
        self.ops = defaultdict(dict)
        self.times = defaultdict(list)
        self.mass_checks = []

    @contextmanager
    def section(self, name):
        gpu = self.device.type == "cuda"
        if gpu:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start = time.perf_counter()
        with Ops(self.ops, name) if name != "optimizer" else nullcontext():
            yield
        if gpu:
            end.record()
        else:
            end = time.perf_counter()
        self.times[name].append((start, end))

    def finish(self, net, opt, teacher=None):
        check(isinstance(opt, torch.optim.AdamW), "unsupported optimizer accounting")
        for group in opt.param_groups:
            # 3 for first moment, 4 for second, 2 for bias/epsilon, 3 for the
            # parameter update. One sqrt is listed separately. Decay is optional.
            n = sum(p.numel() for p in group["params"] if p.grad is not None)
            decay = group["weight_decay"] > 0
            log_op(
                self.ops["optimizer"],
                "AdamW.decay" if decay else "AdamW.plain",
                scalar=(12 + int(decay)) * n,
                special=n,
            )
        gpu = self.device.type == "cuda"
        timings = {
            name: sum(a.elapsed_time(b) / 1e3 if gpu else b - a for a, b in pairs)
            for name, pairs in self.times.items()
        }
        peak = dict(
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
        if gpu:
            peak.update(
                allocated_peak_bytes=torch.cuda.max_memory_allocated(self.device),
                reserved_peak_bytes=torch.cuda.max_memory_reserved(self.device),
            )
        if self.mass_checks:
            from architecture.mass_audit import summary

            peak["mass_audit"] = summary(self.mass_checks)
        return dict(
            ops=dict(self.ops),
            instrumented_phase_seconds=timings,
            logical_bytes=logical_bytes(net, opt, teacher),
            **peak,
        )


def reduce_ops(parts):
    combined = defaultdict(dict)
    summary = defaultdict(Counter)
    for worker in parts:
        for phase, ops in worker["ops"].items():
            for op, counts in ops.items():
                combined[phase].setdefault(op, Counter()).update(counts)
                summary[phase].update(counts)
    total = {k: sum(v[k] for v in summary.values()) for k in FIELDS}
    return dict(operators=dict(combined), phases=dict(summary), total=total)


def combine(parts, step, measured, replay):
    check(
        len(parts) > 0
        and measured["width"] == replay["width"]
        and measured["batch"] == replay["batch"],
        "mismatched execution",
    )
    reduced = reduce_ops(parts)
    check(reduced["total"]["matrix_flops"] > 0, "no observed matrix operations")
    return dict(
        version=VERSION,
        step=step,
        width=measured["width"],
        batch=measured["batch"],
        positions=measured["width"] * measured["batch"],
        world=len(parts),
        instrumented_seconds=measured["seconds"],
        replay_seconds=replay["seconds"],
        workers=[
            dict(
                rank=i,
                **{k: v for k, v in worker.items() if k != "ops"},
                matrix_flops=reduce_ops([worker])["total"]["matrix_flops"],
            )
            for i, worker in enumerate(parts)
        ],
        **reduced,
    )


def rates(execution, profile):
    check(
        execution["version"] in (VERSION, "icml2027-execution-v1")
        and profile["width"] == execution["width"]
        and execution["step"] < profile["first"],
        "execution profile identity",
    )
    n = execution["positions"]
    unit = execution["total"]["matrix_flops"] / n
    tps = profile["training_throughput"]
    result = dict(
        version=execution["version"],
        sample_step=execution["step"],
        width=profile["width"],
        sampled_positions=n,
        world=execution["world"],
        matrix_flops_per_position=unit,
        unmasked_matrix_flops_per_position=unit
        + execution["total"].get("fused_causal_savings_estimate", 0) / n,
        estimated_global_matrix_tflops=unit * tps / 1e12,
        estimated_per_gpu_matrix_tflops=unit * tps / 1e12 / execution["world"],
        measured_positions_per_second=tps,
        measured_peak_board_gib=profile["peak_board_gib"],
        mean_board_fraction=profile["mean_board_fraction"],
        mean_gpu_busy=profile["mean_gpu_busy"],
    )

    if execution["version"] == "icml2027-execution-v1":
        result.pop("unmasked_matrix_flops_per_position")
    return result


def finalize(out, profile, digest):
    n = profile["width"]
    path = out / f"execution-{n}.json"
    check(sha(path) == digest, "execution record changed")
    report = rates(read(path), profile)
    save(out / f"cost-profile-{n}.json", report)
