"""A symmetric residual computed once from the two selected historical value pages."""
from functools import partial

import torch

from confirmation_training.binding import bind
from cycle_two.reader import rms
from equality_probe import run as control
from iterative.reader import flatten_heads
from state_loop.model import StateReader, make

OPTIONS = ("sum", "squares", "product")


def compare(bias, values, valid, operation):
    """Return [batch, block, slot, channel] and the two-page availability mask."""
    if operation not in OPTIONS:
        raise ValueError("unregistered comparison")
    if (values.ndim != 5 or valid.ndim != 3 or bias.ndim != 4
            or values.shape[:2] != valid.shape[:2] or bias.shape[:2] != valid.shape[:2]
            or valid.dtype != torch.bool or values.shape[-2] != 48
            or valid.shape[-1] != 48 or bias.shape[-2:] != (32, 32)):
        raise ValueError("expected the recent page plus two historical pages")
    complete = valid[..., 16:].all(-1)[..., None, None]
    coeff = bias.float().unflatten(-1, (2, 16)).transpose(2, 3)
    coeff = coeff.masked_fill(~complete.unsqueeze(-1), 0.).softmax(-1)
    pages = flatten_heads(values[..., 16:, :]).float().unflatten(-2, (2, 16))
    pages = pages.masked_fill(~complete.unsqueeze(-1), 0.)
    a, b = rms(coeff @ pages).unbind(2)
    if operation == "sum":
        side = (a + b) * 0.5
    elif operation == "squares":
        side = (a.square() + b.square()) * 0.5
    else:
        side = a * b
    return side, complete


class PairedReader(StateReader):
    def __init__(self, cfg, *, operation):
        super().__init__(cfg)
        if operation not in OPTIONS:
            raise ValueError("unknown operation")
        self.operation = operation
        self.enabled = True

    def condition(self, plan, bank, offset):
        condition, bias = super().condition(plan, bank, offset)
        if not self.enabled:
            return condition, bias
        if condition.device.type != "cpu" or condition.dtype != torch.float32:
            raise ValueError("generated CPU FP32 comparison only")
        combined, complete = compare(bias, bank[2], bank[3], self.operation)
        additional = rms(self.exact(combined)).masked_fill(~complete, 0.)
        return condition + additional, bias


def build(arm, operation):
    if arm not in ("P1", "P2") or operation not in OPTIONS:
        raise ValueError("unregistered fit")
    create = bind(make, StateReader=partial(PairedReader, operation=operation))
    return bind(control.model_for, make=create)(arm)
