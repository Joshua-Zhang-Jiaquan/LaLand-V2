"""Bounded, per-stream history and predictive read geometry."""

from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .muir import linear
from .telemetry import active


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-6)


@dataclass
class History:
    count: int = 0
    total_pages: int = 0
    partial: Tensor | None = None
    recent: Tensor | None = None
    local_keys: Tensor | None = None
    keys: Tensor | None = None
    codes: Tensor | None = None

    def detach(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Tensor):
                setattr(self, f.name, value.detach())

    def page_index(self, position):
        """Map a zero-based evidence token to an active remote page."""
        page = position // 128
        if (
            self.keys is not None
            and self.total_pages - self.keys.size(1) <= page < self.total_pages
        ):
            return page - self.total_pages + self.keys.size(1)
        return None


class Probes(nn.Module):
    def __init__(self, r):
        super().__init__()
        n = r["probe_width"]
        self.P = nn.Parameter(torch.eye(n)[: r["readout_width"]].clone(), requires_grad=False)
        self.U = nn.Parameter(
            torch.eye(n)[: r["prefix_probes"]].T.contiguous(), requires_grad=False
        )
        self.register_buffer("scale", torch.tensor(1.0))

    def forward(self, memory, gain):
        with torch.autocast(memory.device.type, enabled=False):
            weights = self.U.view(*gain.shape, -1) * gain[..., None]
            raw = memory.transpose(-1, -2) @ weights
            return self.P @ raw.flatten(1, 2)


def append(old, x):
    return x if old is None else torch.cat((old, x), dim=1)


class Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        s = self.spec = c["history"]
        self.key = linear(s["local_value"], s["local_key"])
        self.code = linear(s["local_value"], s["remote_code"])
        self.query = linear(c["backbone"]["width"], (1 + s["attention_queries"]) * s["query_width"])

    def compress(self, keys, records):
        k = unit(keys.unflatten(1, (-1, 4, 2)).float().sum(3))
        v = self.code(records.unflatten(1, (-1, 4, 2)).float().mean(3))
        return k.to(torch.bfloat16), v.to(torch.bfloat16)

    def commit(self, h, reads, P):
        """Pool only complete 16-token groups. Retain a single FP32 partial sum."""
        size = self.spec["commit_stride"]
        n = h.count % size
        h.count += reads.size(1)
        if n:
            take = min(size - n, reads.size(1))
            h.partial = h.partial + reads[:, :take].sum(1)
            if n + take < size:
                return
            sums = h.partial[:, None]
            reads = reads[:, take:]
        else:
            sums = reads[:, :0]
        end = reads.size(1) // size * size
        if end:
            sums = torch.cat((sums, reads[:, :end].unflatten(1, (-1, size)).sum(2)), 1)
        h.partial = reads[:, end:].sum(1)
        if not sums.size(1):
            return
        records = unit(F.linear(sums / size, P))
        keys = unit(self.key(records))
        h.local_keys = append(h.local_keys, keys.bfloat16())
        h.recent = append(h.recent, records.bfloat16())
        group = self.spec["move_oldest_when_full"]
        move = (h.recent.size(1) - self.spec["recent_retained_min_when_full"]) // group * group
        if move > 0:
            k, v = self.compress(h.local_keys[:, :move], h.recent[:, :move])
            cap = self.spec["archive_pages"]
            h.keys = append(h.keys, k)[:, -cap:].contiguous()
            h.codes = append(h.codes, v)[:, -cap:].contiguous()
            h.total_pages += move // group
            h.recent = h.recent[:, move:].clone()
            h.local_keys = h.local_keys[:, move:].clone()

    def forward(self, h, last, mode="full", oracle=None):
        s = self.spec
        b = last.size(0)
        zero = last.new_zeros((b, s["attention_queries"], s["local_value"]), dtype=torch.float32)
        empty = torch.empty((b, 0), device=last.device, dtype=torch.long)
        if h.recent is None or mode == "none":
            return zero, empty, empty.float()
        q = unit(self.query(last).view(b, -1, s["query_width"]))
        keys, values = h.local_keys.float(), h.recent.float()
        age = torch.arange(keys.size(1) - 1, -1, -1, device=last.device).expand(b, -1)
        ids, scores = empty, empty.float()
        with torch.autocast(last.device.type, enabled=False):
            if h.keys is not None and mode != "recent":
                scores = (h.keys.float() * q[:, 0, None, None]).sum(-1).amax(-1)
                n = scores.size(1)
                ids = (
                    n
                    - 1
                    - scores.flip(1).argsort(descending=True, stable=True)[
                        :, : s["archive_top_pages"]
                    ]
                )
                metrics = active.get()
                k = s["archive_top_pages"]
                if metrics is not None and n > k and len(metrics.ranges["router_margin"]) < 64:
                    top = scores.detach().topk(k + 1, dim=-1).values
                    metrics.observe(
                        "router_margin", (top[:, k - 1] - top[:, k]) * s["cosine_multiplier"]
                    )
                if oracle is not None:
                    # Evaluation-only oracle. Never called with gold pages in training.
                    if self.training or b != 1:
                        raise ValueError("Oracle retrieval requires one evaluation stream")
                    ids = torch.tensor(
                        [list(dict.fromkeys([*oracle, *ids[0].tolist()]))[: ids.size(1)]],
                        device=last.device,
                    )
                lane = torch.arange(b, device=last.device)[:, None]
                remote_keys = h.keys[lane, ids].flatten(1, 2).float()
                remote_values = unit(h.codes[lane, ids].flatten(1, 2).float() @ self.code.weight)
                ends = (ids + h.total_pages - n)[..., None] * 8 + torch.arange(
                    2, 9, 2, device=last.device
                )
                age = torch.cat((age, h.count // 16 - ends.flatten(1)), 1)
                keys = torch.cat((keys, remote_keys), 1)
                values = torch.cat((values, remote_values), 1)
            scores = scores * s["cosine_multiplier"]
            weights = (q[:, 1:] @ keys.transpose(1, 2)) * s["cosine_multiplier"]
            weights = weights - s["age_penalty"] * torch.log1p(
                age[:, None].float() + h.count % 16 / 16
            )
            return weights.softmax(-1) @ values, ids, scores


def geometry(dictionary, relative=1e-4, floor=1e-8):
    """Return R = D G^-1 for slots stored as rows. Z* = F @ R, read = Z @ R.T."""
    with torch.autocast(dictionary.device.type, enabled=False):
        d = dictionary.detach()
        gram = d.mT @ d
        metrics = active.get()
        if metrics is not None and len(metrics.ranges["dictionary_effective_rank"]) < 64:
            # Participation ratio of the eigenvalues of the unregularized Gram matrix.
            rank = gram.diagonal(dim1=-2, dim2=-1).sum(-1).square() / gram.square().sum(
                (-2, -1)
            ).clamp_min(1e-20)
            metrics.observe("dictionary_effective_rank", rank)
        ridge = (gram.diagonal(dim1=-2, dim2=-1).mean(-1) * relative).clamp_min(floor)
        gram.diagonal(dim1=-2, dim2=-1).add_(ridge[..., None])
        try:
            lower = torch.linalg.cholesky(gram)
        except torch.linalg.LinAlgError:
            if metrics is not None:
                metrics.counts["cholesky_failures"] += 1
            raise
        return torch.linalg.solve_triangular(lower, d.mT, upper=False).mT
