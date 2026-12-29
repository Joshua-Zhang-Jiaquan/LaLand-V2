"""One bounded, synthetic, eight-rank operator run. No submission or training code."""

from datetime import timedelta
import gc
from importlib.metadata import version, PackageNotFoundError
import os
import socket
import time

import torch
import torch.distributed as dist
from . import protocol as p, trial, verify
from .protocol import check


class Stopped(Exception):
    def __init__(self, reason, ranks):
        self.report = dict(reason=reason, ranks=ranks)


def gather(item):
    out = [None] * p.WORLD
    dist.all_gather_object(out, item)
    return out


def device_record(rank):
    props = torch.cuda.get_device_properties(rank)
    uuid = getattr(props, "uuid", None)
    check(uuid and torch.cuda.is_bf16_supported(), "physical BF16 device required")
    try:
        triton_version = version("triton")
    except PackageNotFoundError:
        triton_version = "unavailable"
    return dict(
        rank=rank,
        device=props.name,
        cc=list(torch.cuda.get_device_capability(rank)),
        memory=props.total_memory,
        uuid=p.sha(str(uuid).encode()),
        node=p.sha(socket.gethostname().encode()),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
        triton=triton_version,
        tf32=torch.backends.cuda.matmul.allow_tf32,
        bf16_reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )


def external(device):
    free, total = torch.cuda.mem_get_info(device)
    return max(0, total - free - torch.cuda.memory_reserved(device))


def clear(device):
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()


class Session:
    def __init__(self, rank, start):
        self.rank = rank
        self.start = start
        self.device = torch.device("cuda", rank)
        self.total = torch.cuda.get_device_properties(rank).total_memory

    def step(self, op):
        # All rank-local work, including setup and checks, follows one exchange
        # order. A failure on a single GPU ends the suite on all workers.
        dist.barrier()
        try:
            if time.monotonic_ns() - self.start >= p.SOFT * 10**9:
                raise trial.Rejected("deadline")
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            before = external(self.device)
            result = op()
            torch.cuda.synchronize(self.device)
            board = max(before, external(self.device)) + torch.cuda.max_memory_reserved(self.device)
            if board >= p.BOARD * self.total:
                raise trial.Rejected("board_limit")
            if time.monotonic_ns() - self.start >= p.SOFT * 10**9:
                raise trial.Rejected("deadline")
            item = (None, result)
        except torch.cuda.OutOfMemoryError:
            item = ("oom", None)
        except trial.Rejected as exc:
            item = (str(exc), None)
        except Exception:
            item = ("runtime", None)
        results = gather(item)
        errors = [i for i, (failure, _) in enumerate(results) if failure]
        if errors:
            raise Stopped(results[errors[0]][0], errors)
        return [sample for _, sample in results]

    def setup(self):
        self.model = trial.make_head(self.device)

    def correctness(self, mode, case):
        info = p.layouts(case, self.rank)
        n = info["rows"]
        if info["case"] == "scores":
            work = trial.Scores(self.rank, n, self.device, p.VOCAB)
        else:
            work = trial.Work(self.model, self.rank, n, self.device)
        row = trial.safety(work, mode, info["baseline_keep"], info["candidate_keep"])
        if row["counts"] != p.counts(case, self.rank):
            raise trial.Rejected("shape")
        return dict(row, rank=self.rank, seed=info["seed"])

    def allocate(self):
        clear(self.device)
        self.work = trial.Work(self.model, self.rank, p.rank_rows(self.rank), self.device)

    def peak(self, mode, tile, keep):
        clear(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        before = external(self.device)
        torch.cuda.nvtx.range_push(f"vocab/isolated/{mode}/{tile}/{keep}")
        try:
            tensors = self.work.run(mode, tile, keep)
            torch.cuda.synchronize(self.device)
            result = dict(
                allocated=torch.cuda.max_memory_allocated(self.device),
                reserved=torch.cuda.max_memory_reserved(self.device),
                external=[before, external(self.device)],
                calls=list(self.model.native_calls),
            )
            del tensors
            if max(result["external"]) + result["reserved"] >= p.BOARD * self.total:
                raise trial.Rejected("board_limit")
            return result
        finally:
            torch.cuda.nvtx.range_pop()

    def reference(self, tile, keep):
        self.ref = None
        clear(self.device)
        self.ref = self.work.run("original", tile, keep)
        self.events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))

    def interval(self, mode, tile, keep):
        start, end = self.events
        before = time.perf_counter_ns()
        start.record()
        tensors = self.work.run(mode, tile, keep)
        end.record()
        torch.cuda.synchronize(self.device)
        wall = time.perf_counter_ns() - before
        stream = round(start.elapsed_time(end) * 1e6)
        # Keep instrumentation and equality checks outside both intervals.
        trial.compare(
            self.ref, tensors, "native_drift" if mode == "original" else "candidate_drift"
        )
        return [wall, stream]


def suite(session, trace, mode):
    session.step(session.setup)
    for case in p.CASES:
        verified = session.step(lambda: session.correctness(mode, case))
        trace["safety"].append(dict(case=list(case), records=verified))
    session.step(session.allocate)
    for layout in p.TIMINGS:
        _, b, c, tile = layout
        native = session.step(lambda: session.peak("original", tile, b))
        test = session.step(lambda: session.peak(mode, tile, c))
        pairs = [dict(baseline=x, candidate=y) for x, y in zip(native, test, strict=True)]
        cell = dict(layout=list(layout), records=pairs)
        trace["memory"].append(cell)
        failed = [
            i
            for i, r in enumerate(pairs)
            if any(r["candidate"][k] > r["baseline"][k] for k in ("allocated", "reserved"))
        ]
        if failed:
            raise Stopped("memory_regression", failed)
    for layout in p.TIMINGS:
        _, b, c, tile = layout
        session.step(lambda: session.reference(tile, b))
        pairs = []
        for i in range(p.WARMUP + p.PAIRS):
            first = i % 2
            result = {}
            for side in (first, 1 - first):
                m, k = (mode, c) if side else ("original", b)
                result[side] = session.step(lambda: session.interval(m, tile, k))
            pairs.append([first, [a + b for a, b in zip(result[0], result[1], strict=True)]])
        trace["timing"].append(dict(layout=list(layout), pairs=pairs))


def run(out, mode, identity, manifest, start):
    check(
        out.is_absolute()
        and out.resolve() == out
        and out.parent.is_dir()
        and not out.is_relative_to(p.ROOT),
        "fresh private scratch required",
    )
    rank = int(os.environ["LOCAL_RANK"])
    check(
        int(os.environ["WORLD_SIZE"])
        == int(os.environ["LOCAL_WORLD_SIZE"])
        == torch.cuda.device_count()
        == p.WORLD
        and int(os.environ.get("GROUP_RANK", 0)) == 0
        and int(os.environ.get("TORCHELASTIC_RESTART_COUNT", 0)) == 0
        and int(os.environ.get("TORCHELASTIC_MAX_RESTARTS", 0)) == 0
        and 0 <= rank == int(os.environ["RANK"]) < p.WORLD,
        "one eight-H100 node with no automatic retries required",
    )
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(p.ALLOCATOR_FRACTION, rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=150))
    try:
        check(dist.get_world_size() == p.WORLD and dist.get_rank() == rank, "rank mapping")
        expected = (
            identity,
            p.sha(str(out).encode()),
            p.sha(os.environ.get("CUDA_VISIBLE_DEVICES", "").encode()),
        )
        check(all(x == expected for x in gather(expected)), "mixed qualification workers")
        if rank == 0:
            out.mkdir(mode=0o700)
            verify.write(out, "started.json", dict(source=identity, complete=False, passed=False))
        dist.barrier()
        workers = gather(device_record(rank))
        verify.hardware(workers)
        check(mode != "fused_anchor" or workers[0]["triton"] != "unavailable", "missing Triton")
        trace = dict(
            source=identity,
            manifest=manifest,
            workers=workers,
            safety=[],
            memory=[],
            timing=[],
            failure=None,
        )
        try:
            suite(Session(rank, start), trace, mode)
        except Stopped as error:
            trace["failure"] = error.report
        trace["elapsed_ns"] = max(gather(time.monotonic_ns() - start))
        if trace["elapsed_ns"] >= p.SOFT * 10**9 and trace["failure"] is None:
            trace["failure"] = dict(reason="deadline", ranks=list(range(p.WORLD)))
        if rank == 0:
            key = verify.publish(out, trace, mode, identity["release_sha256"])
            print(
                "complete_sha256",
                key,
                "passed",
                trace["failure"] is None,
                "failure",
                trace["failure"],
                flush=True,
            )
        dist.barrier()
        return trace["failure"] is None
    finally:
        dist.destroy_process_group()
