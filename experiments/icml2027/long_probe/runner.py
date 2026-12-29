"""Eight independent synthetic workers. Synchronize host summaries with Gloo."""

from datetime import timedelta
import gc
import hashlib
import json
import os
import time

import torch
import torch.distributed as dist

from . import checks, schema as s
from .kv import Work


def classify(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return "out_of_memory"
    if isinstance(exc, NotImplementedError):
        return "unsupported"
    if isinstance(exc, (FloatingPointError, ArithmeticError)):
        return "numerical"
    if isinstance(exc, (ValueError, AssertionError)):
        return "invalid"
    if isinstance(exc, RuntimeError):
        return "runtime"
    return "unexpected"


def gather(value):
    parts = [None] * s.WORLD
    dist.all_gather_object(parts, value)
    return parts


def attempt(fn, fields, sync, exchange=gather):
    """Classify a local failure before crossing the next collective boundary."""
    try:
        row = fn()
        sync()
        s.valid(row, fields)
        if fields == s.INTERVAL:
            s.timing([row] * s.REPEATS)
        outcome = (None, row)
    except Exception as exc:
        outcome = (classify(exc), None)
    parts = exchange(outcome)
    s.require(len(parts) == s.WORLD)
    errors = [kind for kind, _ in parts if kind]
    if errors:
        return dict(error=errors[0], failed_ranks=len(errors))
    return dict(stats=s.reduce_rows([row for _, row in parts], fields))


def interval(work, method):
    """Time one forward + reverse pass over an already constructed stream."""
    device = work.device
    start, mid, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    wall = time.perf_counter()
    start.record()
    out = work.forward(method)
    mid.record()
    grad = work.backward(out)
    end.record()
    torch.cuda.synchronize(device)
    elapsed = 1000 * (time.perf_counter() - wall)
    peak = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    del out, grad
    return dict(
        max_wall_ms=elapsed,
        max_forward_ms=start.elapsed_time(mid),
        max_backward_ms=mid.elapsed_time(end),
        max_allocated_bytes=peak,
        max_reserved_bytes=reserved,
        max_extra_bytes=peak - baseline,
    )


def profile(work, method, collect, barrier, clear, clock=interval):
    result = collect(lambda: work.validate(method), s.KV_FIELDS)
    if "error" in result:
        return result
    # Do not count validation's duplicate outputs or retained allocator blocks
    # against one method, and never purge the allocator between measured repeats.
    ready = collect(clear, ())
    if "error" in ready:
        return ready
    samples = []
    for i in range(s.WARMUP + s.REPEATS):
        barrier()
        row = collect(lambda: clock(work, method), s.INTERVAL)
        if "error" in row:
            return row
        if i >= s.WARMUP:
            samples.append(row["stats"])
    s.timing(samples)
    return dict(**result, intervals=samples)


def suite(rank, device):
    records = {}

    def collect(fn, fields):
        return attempt(fn, fields, lambda: torch.cuda.synchronize(device))

    def clear():
        gc.collect()
        torch.cuda.empty_cache()
        return {}

    def seed(n):
        return s.BASE + 257 * n + rank

    for i, kind in enumerate(s.CORRECTION):
        key = f"correction-{kind}"
        records[key] = collect(
            lambda: checks.correction(kind, seed(i), device), s.CORRECTION_FIELDS
        )
    for i, (q, k) in enumerate(s.DENSE, len(s.CORRECTION)):
        key = f"dense-{q}-{k}"
        records[key] = collect(lambda: checks.dense(q, k, seed(i), device), s.DENSE_FIELDS)
    for i, name in enumerate(s.PREFIX, len(s.CORRECTION) + len(s.DENSE)):
        key = f"prefix-{name}"
        records[key] = collect(lambda: checks.prefix(name, seed(i), device), s.PREFIX_FIELDS)
    for i, case in enumerate(s.GRID, len(records)):
        items = []

        def prepare():
            clear()
            items.append(Work(case, seed(i), device))
            return {}

        prep = collect(prepare, ())
        for method in s.METHODS:
            key = f"kv-{case.name}-{method}"
            if "error" in prep:
                records[key] = prep
            else:
                records[key] = profile(items[0], method, collect, dist.barrier, clear)
        items.clear()
    return records


def report_for(records, pin, stack):
    derived = s.derive(records)
    report = dict(
        plan=s.plan(),
        source_sha256=pin,
        stack=stack,
        records=records,
        derived=derived,
        status="incomplete" if derived["failures"] else "complete",
    )
    s.verify(report, pin)
    return report


def publish(target, report):
    """Local rank 0 writes a single receipt after validating the aggregate."""
    blob = (
        json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    staging = target / ".summary.tmp"
    final = target / "summary.json"
    s.require(not final.exists() and not final.is_symlink())
    with staging.open("xb") as fp:
        fp.write(blob)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(staging, final)
    content = final.read_bytes()
    s.require(content == blob)
    s.verify(json.loads(content), report["source_sha256"])
    return hashlib.sha256(content).hexdigest()


def admission(rank):
    s.require(torch.cuda.is_available() and torch.cuda.device_count() == s.WORLD)
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    props = torch.cuda.get_device_properties(rank)
    s.require("H100" in props.name and "MIG" not in props.name)
    s.require(torch.cuda.get_device_capability(rank) == (9, 0) and torch.cuda.is_bf16_supported())
    s.require(props.total_memory >= 32 * 2**30 and torch.cuda.mem_get_info(rank)[0] >= 8 * 2**30)
    torch.cuda.set_per_process_memory_fraction(0.25, rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    stack = dict(
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
        device="H100",
        capability=[9, 0],
        memory_bytes=props.total_memory,
    )
    return stack


def run(target, pin, rank):
    dist.init_process_group("gloo", timeout=timedelta(minutes=10))
    try:
        s.require(dist.get_world_size() == s.WORLD and dist.get_rank() == rank)
        try:
            stack = admission(rank)
            # Local ranks must see the same ordinal map. The map and even its
            # fingerprint stay private to this rendezvous.
            visibility = hashlib.sha256(
                os.environ.get("CUDA_VISIBLE_DEVICES", "").encode()
            ).hexdigest()
            local = (pin, visibility, stack)
        except Exception:
            local = None
        peers = gather(local)
        s.require(local is not None and all(x is not None for x in peers))
        s.require(all(x[:2] == local[:2] for x in peers))
        s.require(
            all(all(x[2][k] == stack[k] for k in stack if k != "memory_bytes") for x in peers)
        )
        stack["memory_bytes"] = min(x[2]["memory_bytes"] for x in peers)

        def init():
            if rank == 0:
                target.mkdir(mode=0o700, exist_ok=False)
            return {}

        s.require("error" not in attempt(init, (), lambda: None))
        records = suite(rank, torch.device("cuda", rank))
        report = report_for(records, pin, stack)

        def save():
            if rank == 0:
                sha = publish(target, report)
                print(
                    json.dumps(
                        {"status": report["status"], "summary_sha256": sha}, sort_keys=True
                    ),
                    flush=True,
                )
            return {}

        s.require("error" not in attempt(save, (), lambda: None))
        # Publish partial diagnostics before marking a runtime failure. Ordinary
        # negative measurements are completed observations and do not raise.
        s.require(report["status"] == "complete")
    finally:
        dist.destroy_process_group()
