"""Track visible PyTorch storage bytes for the isolated archive backward."""

import json
from collections import Counter
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import tree_leaves
from torch.utils._python_dispatch import TorchDispatchMode
import torch
from architecture.archive import Pages
from .sparse_trial import GroupedPages, SparsePages


class Payload(TorchDispatchMode):
    def __init__(self, exclude):
        self.exclude = {StorageWeakRef(t.untyped_storage()) for t in exclude}
        self.active = {}
        self.cumulative = Counter()
        self.peak = 0
        self.peak_kv = 0

    def record(self, x, op):
        if x.layout == torch.sparse_coo:
            self.record(x._values(), op)
            self.record(x._indices(), op)
            return
        if x.layout != torch.strided:
            return
        s = x.untyped_storage()
        k = StorageWeakRef(s)
        if k in self.exclude or k in self.active or s.nbytes() == 0:
            return
        self.active[k] = (s.nbytes(), x.dtype == torch.bfloat16)
        self.cumulative[(op, x.dtype == torch.bfloat16)] += s.nbytes()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        previous = len(self.active)
        for t in tree_leaves(out):
            if torch.is_tensor(t):
                self.record(t, func._schema.name)
        if len(self.active) > previous:
            self.active = {k: v for k, v in self.active.items() if not k.expired()}
            self.peak = max(self.peak, sum(n for n, _ in self.active.values()))
            self.peak_kv = max(self.peak_kv, sum(n for n, is_kv in self.active.values() if is_kv))
        return out


def sample(cls, segments=16, style="random", dim=1, batch=1):
    if style not in ("random", "repeat", "empty") or segments not in (4, 8, 16, 32, 64, 128):
        raise ValueError("unknown trace")
    torch.manual_seed(308)
    refs = []
    sources = []
    outputs = []
    upstream = []
    excluded = []

    def pack(x):
        excluded.append(x)
        return x

    k = v = None
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        for i in range(segments):
            refs.append(sum(torch.is_tensor(y) for y in tree_leaves((k, v))))

            def leaf():
                t = torch.randn(batch, 256, 1, 16, dim, dtype=torch.bfloat16, requires_grad=True)
                sources.append(t)
                return t

            k = cls.append(k, leaf())
            v = cls.append(v, leaf())
            cut = (torch.arange(128)[None, :, None] * 2 + i * 256).expand(batch, -1, 1)
            prior = (
                torch.floor(torch.rand(batch, 128, 2) * (cut - 1).clamp_min(1))
                .long()
                .masked_fill(cut < 2, -1)
            )
            if style == "repeat":
                prior = prior.clamp_max(0)
            keys = torch.cat((cut - 1, prior), -1)
            if style == "empty":
                keys.fill_(-1)
            for data in (k, v):
                y = data.fetch(keys)
                outputs.append(y)
                upstream.append(torch.randn_like(y))
    t = Payload(excluded + outputs + upstream + sources)
    t.references = refs
    with t:
        torch.autograd.backward(outputs, upstream)
    return t, tuple(x.grad for x in sources)


def metrics(t):
    return dict(
        peak_tensor_bytes=t.peak,
        cumulative_tensor_bytes=sum(t.cumulative.values()),
        peak_bf16_bytes=t.peak_kv,
        cumulative_bf16_bytes=sum(n for (_, data), n in t.cumulative.items() if data),
        cumulative_add_bf16_bytes=t.cumulative[("aten::add", True)],
        cumulative_dense_conversion_bytes=t.cumulative[("aten::_to_dense", True)],
        max_input_tensor_references=max(t.references),
        sum_input_tensor_references=sum(t.references),
    )


def compare(segments, style):
    rows = {}
    base = None
    for cls in (Pages, SparsePages, GroupedPages):
        t, grad = sample(cls, segments, style)
        if base is None:
            base = grad
        else:
            torch.testing.assert_close(grad, base, atol=0, rtol=0)
        rows[cls.__name__] = metrics(t)
    return dict(segments=segments, visits=style, exact=True, **rows)


if __name__ == "__main__":
    for style in ("random", "repeat", "empty"):
        for segments in (4, 16, 32, 64, 128):
            print(json.dumps(compare(segments, style), sort_keys=True), flush=True)
