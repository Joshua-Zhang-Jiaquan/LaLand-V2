"""Correct the first read only by the evidence change under a new query."""

import math

import torch
from torch import nn

import model as block
from cycle_two.reader import rms
from iterative.reader import feedback_enabled, flatten_heads, linear_read


class ResidualReader(nn.Module):
    def __init__(self, first):
        super().__init__()
        # Reuse the actual initialized weights, registration order and optimizer keys.
        self.cfg = first.cfg
        self.slot = first.slot
        for name, module in first.named_children():
            self.add_module(name, module)

    def forward(self, plan, bank, clean, past, seeds, offset, teacher, rounds=None):
        c = self.cfg
        if teacher is not None or rounds not in (None, 1, 2):
            raise ValueError("deterministic reader supports one or two reads")
        state, _, values, valid, count = bank
        projected = rms(self.project(plan))
        rot = block.LaLaLanD.rotation(self, plan, offset * c.block_size)

        def heads(x):
            return x.unflatten(-1, (c.kv_heads, c.dh)).transpose(2, 3)

        keys = rms(heads(self.key(flatten_heads(values))))
        mask = valid[:, :, None, None, :]

        def read(source):
            q = heads(self.query(source))
            linear = linear_read(block.rope_rms(q, rot), state, count)
            with block.fp32(q):
                scores = (rms(q) @ keys.transpose(-1, -2)) / math.sqrt(c.dh)
                prob = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1)
                slots = prob.masked_fill(~mask, 0.0) @ values.float()
            return (
                rms(self.readout(flatten_heads(linear))),
                rms(self.exact(flatten_heads(slots))),
                scores[..., c.page_size :].sum(2),
            )

        # Preserve the first reader's arithmetic, including pointer scaling order.
        source = rms(projected + projected + self.slot)
        linear, exact, score = read(source)
        u, v, p = self.gates(source).float().sigmoid().chunk(3, -1)
        memory = u * linear + v * exact
        cell = self.cells[0]
        z = cell(projected, projected + memory, None) + cell.gate.float().sigmoid() * memory
        bias = p * score / math.sqrt(c.kv_heads)

        if rounds != 1 and feedback_enabled.get():
            # Only the query changes. A repeated read cancels exactly. The three
            # shared gates start near sigmoid(-3), allowing small corrections
            # without adding a second full cell residual to every slot.
            updated = rms(z + projected + self.slot)
            next_linear, next_exact, next_score = read(updated)
            gates = (self.gates(updated).float() + c.correction_logit).sigmoid()
            u, v, p = gates.chunk(3, -1)
            z = z + u * (next_linear - linear) + v * (next_exact - exact)
            bias = bias + p * (next_score - score) / math.sqrt(c.kv_heads)

        aux = plan.new_zeros(len(plan), dtype=torch.float32)
        return (plan + self.output(self.norm(z)), bias), None, None, aux
