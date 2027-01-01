"""A symmetric residual using only the two native, complete historical value pages."""

from contextlib import contextmanager
from math import sqrt
from types import MethodType

import torch
from torch import nn

from cycle_three.model import Model
from cycle_two.reader import rms
from equality_probe.run import model_for, need, signature
from iterative.reader import flatten_heads

MODES = ("native", "additive", "distance")
SCALE = 68 / 5


def compare(a, b, mode):
    """One scaled coordinate vector and its mean, with or without the cross term."""
    need(a.shape == b.shape and a.shape[-1:] == (16,) and mode in MODES[1:],
         "expected two projected pages and a registered comparison")
    d = (a - b).square() if mode == "distance" else a.square() + b.square()
    d = SCALE * d
    return torch.cat((d, d.mean(-1, keepdim=True)), -1)


class Quadratic(nn.Module):
    """Per block, read two 16-slot pages and return a shared [B,S,1,32] residual."""

    def __init__(self, value_width, width, mode):
        super().__init__()
        need((value_width, width) == (16, 32) and mode in MODES[1:], "expected tiny P2")
        self.mode = mode
        self.reduce = nn.Linear(136, 16, bias=False)
        self.project = nn.Linear(17, width, bias=False)
        nn.init.zeros_(self.project.weight)
        i, j = torch.triu_indices(value_width, value_width)
        self.register_buffer("i", i, persistent=False)
        self.register_buffer("j", j, persistent=False)
        self.register_buffer("center", (i == j).float(), persistent=False)
        self.register_buffer("scale", torch.where(i == j, 1., sqrt(2.)), persistent=False)

    def moments(self, pages):
        """Center the mean normalized outer product at I and pack the upper triangle."""
        x = rms(pages).transpose(-2, -1)
        products = x.index_select(-2, self.i) * x.index_select(-2, self.j)
        # Canonical summation per coordinate, including when slots repeat.
        mean = products.sort(dim=-1).values.mean(-1)
        return (mean - self.center) * self.scale

    def features(self, values, valid):
        need(values.ndim == 5 and values.shape[2:] == (2, 48, 8)
             and valid.shape == (*values.shape[:2], 48) and valid.dtype == torch.bool
             and values.device.type == valid.device.type == "cpu"
             and values.dtype == self.reduce.weight.dtype == self.project.weight.dtype == torch.float32
             and not torch.is_autocast_enabled("cpu"), "expected a tiny P2 CPU FP32 value bank")
        complete = valid[..., 16:].all(-1, keepdim=True)
        slots = flatten_heads(values[..., 16:, :]).masked_fill(~complete.unsqueeze(-1), 0.)
        pages = slots.unflatten(-2, (2, 16))
        a, b = self.reduce(self.moments(pages)).unbind(-2)
        return compare(a, b, self.mode).masked_fill(~complete, 0.)

    def forward(self, values, valid):
        # A bias-free output maps even an invalid additive pair exactly to zero.
        return self.project(self.features(values, valid)).unsqueeze(-2)


def _read(self, noisy, t, rot, plan, bank, ck=False, keep_body=0, streamed=False):
    need(len(bank) == 5 and not (ck or keep_body or streamed),
         "generated comparison requires no direct copy or checkpointing")
    h, anchor, mass = Model.denoise(self, noisy, t, rot, plan, bank)
    if self.pair.mode != "off":
        need(h.shape == plan.shape and h.shape[-2:] == (32, 32), "unexpected AR hidden slots")
        h = h + self.pair(bank[2], bank[3])
    return h, anchor, mass


def build(arm, mode):
    """Return the seeded model and its signature before adding the optional branch."""
    need(arm == "P2" and mode in MODES, "unregistered model or reader")
    model = model_for(arm)
    c = model.cfg
    need(type(model) is Model and c.text_vocab == 96 and c.decoder == "ar"
         and c.tied and c.rounds == 2 and c.query_mode == "fixed", "unexpected tiny P2")
    base = signature(model)
    if mode != "native":
        model.pair = Quadratic(c.kv_heads * c.dh, c.d_model, mode)
        model.denoise = MethodType(_read, model)
    return model, base


@contextmanager
def switch(model, mode):
    """Temporarily omit the residual or remove its cross term at fixed weights."""
    head = getattr(model, "pair", None)
    need(type(head) is Quadratic and mode in ("off", "additive"), "invalid reader control")
    saved = head.mode
    try:
        head.mode = mode
        yield
    finally:
        head.mode = saved
