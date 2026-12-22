"""Context groups for ordered Muir streams with independent truncated gradients."""

from collections import defaultdict
from dataclasses import dataclass
from math import prod

import torch
import torch.distributed as dist

from .memory import History
from .model import Stream
from .telemetry import active


@dataclass
class ContextGroup:
    group: object
    first_rank: int
    size: int
    rank: int

    def transfer(self, owner, stream, teacher_cache, device):
        """Collectively transfer detached states only. Pack buffers by dtype."""
        source = self.first_rank + owner
        sending = self.rank == owner
        meta = [None]
        if sending:
            h = stream.history
            tensors = [stream.last, h.partial, h.recent, h.local_keys, h.keys, h.codes]
            tensors.extend(t for pair in stream.cache for t in pair)
            tensors.extend(t for pair in teacher_cache or [] for t in pair)
            spec = [None if t is None else (t.dtype, tuple(t.shape)) for t in tensors]
            meta[0] = (h.count, h.total_pages, len(stream.cache), spec)
        dist.broadcast_object_list(meta, src=source, group=self.group, device=device)
        count, pages, layers, spec = meta[0]
        groups = defaultdict(list)
        for i, info in enumerate(spec):
            if info is not None:
                groups[info[0]].append(i)
        received = [None] * len(spec)
        for dtype, indices in groups.items():
            sizes = [prod(spec[i][1]) for i in indices]
            if sending:
                buffer = torch.cat([tensors[i].detach().reshape(-1) for i in indices])
            else:
                buffer = torch.empty(sum(sizes), dtype=dtype, device=device)
            dist.broadcast(buffer, src=source, group=self.group)
            metrics = active.get()
            if metrics is not None and not sending:
                metrics.counts["context_bytes"] += buffer.numel() * buffer.element_size()
            for i, piece in zip(indices, buffer.split(sizes)):
                received[i] = piece.view(spec[i][1])
        h = History(count, pages, *received[1:6])
        cache = list(zip(received[6::2], received[7::2]))
        return Stream(cache[:layers], received[0], h), cache[layers:] or None


class Distribution:
    def __init__(self, world, rank, enabled=True):
        self.world, self.rank, self.enabled = world, rank, enabled
        self.groups = {}

    def assign(self, tasks, segment):
        """Group adjacent ranks on long streams when there are fewer streams than workers."""
        n = len(tasks)
        group = None
        if (
            self.enabled
            and 0 < n < self.world
            and self.world % n == 0
            and all(len(ex.ids) > segment for ex, _ in tasks)
        ):
            width = self.world // n
            if width not in self.groups:
                # All global ranks create the groups in exactly the same order.
                for start in range(0, self.world, width):
                    g = (
                        dist.group.WORLD
                        if n == 1
                        else dist.new_group(list(range(start, start + width)))
                    )
                    if start <= self.rank < start + width:
                        self.groups[width] = ContextGroup(g, start, width, self.rank - start)
            group = self.groups[width]
            indices = [self.rank // width]
        else:
            indices = range(self.rank, n, self.world)
        return indices, group
