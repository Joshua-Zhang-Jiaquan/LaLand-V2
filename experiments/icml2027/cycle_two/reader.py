"""A shared latent update whose final evidence alignment also guides the pointer."""

import math

import torch
from torch import nn
from torch.nn import functional as F

import model as block
from architecture.refinement import gaussian
from iterative.reader import Reader as BaseReader
from iterative.reader import feedback_enabled, flatten_heads, linear_read


def rms(x):
    return F.rms_norm(x.float(), (x.size(-1),), eps=1e-6)


class Reader(BaseReader):
    def __init__(self, c):
        super().__init__(c)
        w, h = self.project.out_features, c.kv_heads * c.dh
        self.slot = nn.Parameter(torch.empty(c.block_size, w))
        nn.init.normal_(self.slot, std=0.25)
        self.key = block.linear(h, h).apply(block.LaLaLanD._init)
        self.gates = block.linear(w, 3).apply(block.LaLaLanD._init)

    def forward(self, plan, bank, clean, past, seeds, offset, teacher, rounds=None):
        c = self.cfg
        steps = c.rounds if rounds is None else rounds
        if steps not in (1, 2):
            raise ValueError("expected one or two reads")
        state, _, values, valid, count = bank
        projected = rms(self.project(plan))
        initial = gaussian(projected, seeds, offset) if c.latent_noise else projected
        z = initial
        evolve = c.query_mode == "evolving" and feedback_enabled.get()
        rot = block.LaLaLanD.rotation(self, plan, offset * c.block_size)

        def heads(x):
            return x.unflatten(-1, (c.kv_heads, c.dh)).transpose(2, 3)

        # Nonrotary content keys preserve useful matches at arbitrary distances.
        # Compute them once from the three pages already retrieved for this block.
        keys = rms(heads(self.key(flatten_heads(values))))
        mask = valid[:, :, None, None, :]
        aux = plan.new_zeros(len(plan), dtype=torch.float32)
        if teacher is not None:
            with torch.no_grad(), block.fp32(teacher):
                target = rms(teacher.detach().float() @ self.target_basis.float())

        cell = self.cells[0]
        for i in range(steps):
            source = rms((z if evolve else initial) + projected + self.slot)
            q = heads(self.query(source))
            linear = linear_read(block.rope_rms(q, rot), state, count)
            with block.fp32(q):
                scores = (rms(q) @ keys.transpose(-1, -2)) / math.sqrt(c.dh)
                probs = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1)
                slots = probs.masked_fill(~mask, 0.0) @ values.float()
            distant, exact, pointer = self.gates(source).float().sigmoid().chunk(3, -1)
            # A normalized direct path keeps both reads visible at the next query.
            memory = distant * rms(self.readout(flatten_heads(linear)))
            memory = memory + exact * rms(self.exact(flatten_heads(slots)))
            proposal = cell(z, projected + memory, None)
            estimate = proposal + cell.gate.float().sigmoid() * memory
            if teacher is not None:
                aux = aux + (estimate - target).square().mean((1, 2, 3)) / steps
            if c.latent_noise and i + 1 < steps:
                # Cosine DDIM, theta = pi/2 -> pi/4 -> 0, predicting the clean state.
                z = (estimate + z) / math.sqrt(2.0)
            else:
                z = estimate

        # Exclude the latest page. CopyHead addresses the two historical pages only.
        bias = pointer * scores[..., 16:].sum(2) / math.sqrt(c.kv_heads)
        return (plan + self.output(self.norm(z)), bias), None, None, aux
