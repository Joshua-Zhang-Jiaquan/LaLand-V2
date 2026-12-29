"""Nonleaf control for the standalone gradient lifetime measurement."""

import torch
from torch.utils._pytree import tree_leaves

from long_audit.sparse_cost import Payload
import model as block


def sample(cls, cuts):
    """Operate on synthetic write_kv outputs with the native unbind and page transforms."""
    g = torch.Generator().manual_seed(3641)
    sources = []
    out = []
    upstream = []
    excluded = []
    refs = []
    k_pages = v_pages = None

    def pack(x):
        excluded.append(x)
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        for i in range(cuts):
            refs.append(sum(torch.is_tensor(x) for x in tree_leaves((k_pages, v_pages))))
            # [B, blocks, 32, K/V * heads * head_width] with B=H=1, D=2.
            x = torch.randn(1, 128, 32, 4, dtype=torch.bfloat16, generator=g, requires_grad=True)
            sources.append(x)
            k, v = x.reshape(1, 128, 32, 2, 1, 2).permute(3, 0, 1, 4, 2, 5).unbind(0)
            angle = (i * 4096 + torch.arange(4096, dtype=torch.float32)).reshape(1, 128, 1, 32, 1)
            keys = block.pages(block.rope_rms(k, (angle.cos(), angle.sin())))
            values = block.pages(v)
            k_pages = cls.append(k_pages, keys)
            v_pages = cls.append(v_pages, values)
            end = torch.arange(128)[None, :, None] * 2 + 256 * i
            selected = (torch.rand(1, 128, 2, generator=g) * (end - 1).clamp_min(1)).long()
            ids = torch.cat((end - 1, selected.masked_fill(end < 2, -1)), dim=-1)
            for pages in (k_pages, v_pages):
                read = pages.fetch(ids)
                out.append(read)
                upstream.append(torch.randn(read.shape, generator=g, dtype=read.dtype))
    probe = Payload(excluded + out + upstream + sources)
    probe.references = refs
    with probe:
        torch.autograd.backward(out, upstream)
    return probe, tuple(x.grad for x in sources)
