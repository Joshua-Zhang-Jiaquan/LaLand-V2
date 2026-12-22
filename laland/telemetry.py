"""Detached update diagnostics. All workers participate even if one has no examples."""

import json
import math
import time
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist

active = ContextVar("laland_metrics", default=None)


class Metrics:
    def __init__(self, device, out, step, rank):
        self.device, self.out, self.step, self.rank = device, out, step, rank
        self.ranges = {
            k: [] for k in ("log_decay", "state_norm", "dictionary_effective_rank", "router_margin")
        }
        self.counts = dict(
            replayed_pages=0,
            replay_positions=0,
            skipped_replays=0,
            host_cache_bytes=0,
            context_bytes=0,
            cholesky_failures=0,
        )
        self.elapsed = 0.0
        self.events = []

    @contextmanager
    def collecting(self):
        token = active.set(self)
        try:
            yield self
        except (RuntimeError, FloatingPointError) as e:
            # A failure on a single rank must leave evidence without a collective.
            failure = dict(step=self.step, rank=self.rank, error=type(e).__name__, **self.counts)
            (self.out / f"failure-{self.step:05}-{self.rank}.json").write_text(json.dumps(failure))
            raise
        finally:
            active.reset(token)

    @torch.no_grad()
    def observe(self, key, tensor):
        target = self.ranges[key]
        if len(target) < 64:
            lo, hi = torch.aminmax(tensor.detach().float())
            target.append(torch.stack([lo, hi]))

    @contextmanager
    def replay(self, positions):
        self.counts["replayed_pages"] += 1
        self.counts["replay_positions"] += positions
        if self.device.type == "cuda":
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            yield
            end.record()
            self.events.append((begin, end))
        else:
            start = time.perf_counter()
            yield
            self.elapsed += time.perf_counter() - start

    @torch.no_grad()
    def finish(self):
        if self.events:
            self.events[-1][1].synchronize()
            self.elapsed += sum(a.elapsed_time(b) for a, b in self.events) / 1000
        counts = dict(self.counts, replay_worker_seconds=self.elapsed)
        totals = torch.tensor(list(counts.values()), device=self.device, dtype=torch.float64)
        ranges = []
        for values in self.ranges.values():
            if values:
                pairs = torch.stack(values)
                ranges.append(torch.stack([-pairs[:, 0].min(), pairs[:, 1].max()]))
            else:
                ranges.append(torch.full((2,), -math.inf, device=self.device))
        limits = torch.stack(ranges)
        if dist.is_initialized():
            dist.all_reduce(totals)
            dist.all_reduce(limits, op=dist.ReduceOp.MAX)
        result = {
            k: v if k.endswith("seconds") else int(v) for k, v in zip(counts, totals.tolist())
        }
        result["peak_bytes"] = None
        for k, (negative_min, high) in zip(self.ranges, limits.tolist()):
            if high == -math.inf and negative_min == -math.inf:
                result[k] = None
            elif not math.isfinite(high) or not math.isfinite(negative_min):
                raise FloatingPointError(f"Nonfinite {k}")
            else:
                result[k] = [-negative_min, high]
        return result
