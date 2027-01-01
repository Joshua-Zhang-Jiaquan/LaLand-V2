"""Content-only dependence between two complete, already selected historical pages."""
from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn

from cycle_three.model import Model
from cycle_two.reader import rms
from equality_probe.run import model_for, need, signature
from iterative.reader import flatten_heads

MODES = ("native", "marginal", "joint")


def coupled(x, y, query, mode):
    """Compute both joint token scores and their two marginals on the same prefix."""
    need(mode in MODES[1:] and x.shape == y.shape and x.shape[-2:] == (16, 16)
         and query.shape == x.shape[:-2] + (16,), "invalid pairing inputs")
    scale = 0.25
    dots = x @ y.transpose(-1, -2)
    u = (x * query.unsqueeze(-2)).sum(-1)
    v = (y * query.unsqueeze(-2)).sum(-1)
    logits = (dots + u.unsqueeze(-1) + v.unsqueeze(-2)) * scale
    a = logits.flatten(-2).softmax(-1).unflatten(-1, (16, 16))
    if mode == "marginal":
        a = a.sum(-1, keepdim=True) * a.sum(-2, keepdim=True)
    return (x * (a @ y)).sum(-2)


class Coupling(nn.Module):
    """One read per block shared across all 32 output slots."""

    def __init__(self, value_width, width, mode):
        super().__init__()
        need(mode in MODES[1:], "unexpected augmented reader")
        self.mode = mode
        self.value = nn.Linear(value_width, 16, bias=False)
        self.query = nn.Linear(width, 16, bias=False)
        self.project = nn.Linear(16, width, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, plan, values, valid):
        need(plan.device.type == values.device.type == valid.device.type == "cpu"
             and plan.dtype == values.dtype == torch.float32
             and valid.dtype == torch.bool and valid.shape == (*plan.shape[:2], 48)
             and plan.ndim == 4 and plan.shape[-2] == 32,
             "expected generated single-threaded P1/P2 inputs")
        # Exclude the recent page entirely. Incomplete history contributes zero.
        complete = valid[..., 16:].all(-1, keepdim=True)
        z = flatten_heads(values[..., 16:, :])
        need(z.shape == (*plan.shape[:2], 32, self.value.in_features), "wrong value geometry")
        z = z.masked_fill(~complete.unsqueeze(-1), 0)
        x, y = rms(self.value(z)).split(16, dim=-2)
        q = rms(self.query(plan.mean(-2)))
        r = self.project(coupled(x, y, q, self.mode))
        return r.masked_fill(~complete, 0).unsqueeze(-2)


def _read(self, noisy, t, rot, plan, bank, ck=False, keep_body=0, streamed=False):
    need(len(bank) == 5 and not (ck or keep_body or streamed),
         "generated comparison requires no direct copy or checkpointing")
    h, anchor, mass = Model.denoise(self, noisy, t, rot, plan, bank)
    if self.pair.mode != "off":
        need(h.shape == plan.shape, "wrong predictive shape")
        h = h + self.pair(plan, bank[2], bank[3])
    return h, anchor, mass


def build(arm, mode):
    need(mode in MODES and arm in ("P1", "P2"), "unregistered student")
    model = model_for(arm)
    need(type(model) is Model and model.cfg.text_vocab == 96 and model.cfg.decoder == "ar",
         "unexpected model")
    base = signature(model)
    if mode != "native":
        c = model.cfg
        model.pair = Coupling(c.kv_heads * c.dh, c.d_model, mode)
        model.denoise = MethodType(_read, model)
    return model, base


@contextmanager
def switch(model, mode):
    head = model.pair
    need(mode in ("off", "marginal"), "invalid switch")
    saved = head.mode
    try:
        head.mode = mode
        yield
    finally:
        head.mode = saved
