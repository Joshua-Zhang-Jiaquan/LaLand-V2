"""An optional local causal writer and a physical carry storage census."""

import torch
from torch import nn
from torch.utils._pytree import tree_leaves

import model as block
from controls.attention import banded


class LocalMixer(nn.Module):
    """Mix each clean token with up to 255 predecessors before page projection."""

    def __init__(self, c):
        super().__init__()
        self.window = c.local_window
        self.dh = c.dh
        width = c.kv_heads * c.dh
        self.norm = block.RMS(c.d_model)
        self.qkvg = block.linear(c.d_model, 4 * width)
        self.out = block.linear(width, c.d_model)

    def forward(self, x, rot, bank=None, past=None, offset=0):
        b, s, t, _ = x.shape
        if bank is not None:
            raise ValueError("the local writer does not read the archive")
        keep = self.window - 1
        n = min(offset, keep)
        shape = (b, self.out.in_features // self.dh, n, self.dh)
        if (past is None and n) or (
            past is not None and (len(past) != 2 or any(z.shape != shape for z in past))
        ):
            raise ValueError("local key/value cache does not match the prefix")

        q, k, v, gate = self.qkvg(self.norm(x)).chunk(4, -1)

        def heads(z, rotate):
            z = z.reshape(b, s, t, -1, self.dh).transpose(2, 3)
            if rotate:
                z = block.rope_rms(z, rot)
            return z.transpose(1, 2).flatten(2, 3)

        q, k, v = heads(q, True), heads(k, True), heads(v, False)
        if past is not None:
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        mixed = banded(q, k, v, self.window, tile=128).transpose(1, 2).reshape_as(gate)
        # A narrow view would retain the entire packed QKVG or streamed prefix.
        cache = tuple(z[:, :, -keep:].clone(memory_format=torch.contiguous_format) for z in (k, v))
        return x + self.out(torch.sigmoid(gate) * mixed), cache


class LocalMixin:
    """Use the existing clean encoder interface, including its checkpoint and carry path."""

    def __init__(self, c):
        super().__init__(c)
        if type(c.local_window) is not int or c.local_window not in (0, 256):
            raise ValueError("expected local_window 0 or 256")
        if c.local_window:
            if c.hierarchy or c.decoder != "ar":
                raise ValueError("the local writer requires the flat autoregressive backbone")
            # Leave paired initialization of all downstream reader parameters intact.
            with torch.random.fork_rng(devices=[self.bos.device] if self.bos.is_cuda else []):
                self.encoder.append(LocalMixer(c).apply(self._init))


def archive_bytes(carry):
    """Live tensor storage in a flat model carry across all devices.

    Count each underlying allocation once, including unused storage held by views.
    This excludes autograd graphs, allocator overhead, transient and model memory.
    """
    totals = dict(archive=0, index=0, local=0, recurrent=0)
    if carry is not None:
        history = carry.history
        groups = {
            "archive": (
                carry.keys,
                carry.values,
                carry.route,
                carry.copy_ids,
                None if history is None else history[1],
            ),
            "index": carry.index,
            "local": carry.encoder,
            "recurrent": (
                carry.last,
                carry.prior,
                carry.full,
                carry.latent,
                carry.proposals,
                carry.delay,
                None if history is None else history[0],
            ),
        }
        seen = set()
        for group, data in groups.items():
            for x in tree_leaves(data):
                if isinstance(x, torch.Tensor):
                    storage = x.untyped_storage()
                    if storage not in seen:
                        totals[group] += storage.nbytes()
                        seen.add(storage)
    return {**totals, "total": sum(totals.values())}
