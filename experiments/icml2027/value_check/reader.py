"""Experimental CPU-only diagnostic for possible loss of a signed numerator.

The engine and repair are the previously validated mass-only implementation.
No persistent state outside a cut is needed to make the extra decision.
"""

from types import SimpleNamespace

import torch
from architecture import memory
from confirmation_training.binding import bind
from mass_replay.reader import Adaptive

ROUND = 2.0**-24
ABSOLUTE = 1e-4


@torch.no_grad()
def reasons(state, old, rv, valid, tokens):
    if not (torch.isfinite(state).all() and torch.isfinite(old).all() and torch.isfinite(rv).all()):
        raise ValueError("nonfinite correction input")
    if not (
        state.dtype == old.dtype == torch.float32
        and state.shape == old.shape
        and state.ndim == 5
        and state.size(0) == 1
        and state.shape[:2] == tokens.shape
        and tokens.dtype == torch.long
        and rv.ndim == 5
        and state.size(-2) == 2 * rv.size(-1)
        and rv.dtype in (torch.float32, torch.bfloat16)
        and rv.shape[:3] == state.shape[:3]
        and rv.size(-2) == 48
        and rv.size(-1) + 1 == state.size(-1)
        and valid.shape == (*tokens.shape, 48)
        and valid.dtype == torch.bool
    ):
        raise ValueError("expected one-row linear state and its exact bank")
    residual, previous = state[..., -1], old[..., -1]
    active = tokens > 0
    mass = active & (residual <= previous / 16).any(dim=(-1, -2))
    slots = valid[:, :, 16:]
    removed = active & slots.any(-1)
    peak = rv[:, :, :, 16:].abs().masked_fill(~slots[:, :, None, :, None], 0).amax((-1, -2))
    budget = residual * ABSOLUTE
    prior = ROUND * old[..., :-1].abs().amax(-1)
    selected = (ROUND * peak.float()[..., None]) * (previous - residual).clamp_min(0)
    return (
        mass,
        removed & (prior >= budget).any((-1, -2)),
        removed & (selected >= budget).any((-1, -2)),
    )


class _Witness:
    def __init__(self):
        self.inputs = None
        self.last = None

    def partition(self, *a, **kw):
        if self.inputs is not None:
            raise ValueError("unconsumed bank")
        packet = memory.partition(*a, **kw)
        self.inputs = packet[2:4]
        return packet

    @torch.no_grad()
    def inspect(self, state, old, tokens):
        rv, valid = self.inputs
        self.inputs = None
        self.last = reasons(state, old, rv, valid, tokens)
        mass, prior, selected = self.last
        return torch.nonzero(mass | prior | selected, as_tuple=True)[1]


class Guarded(Adaptive):
    """Own one immutable prefix sequence. Drop on error, as with Adaptive."""

    def __init__(self):
        super().__init__()
        self._witness = _Witness()
        coupled = SimpleNamespace(scan=memory.scan, partition=self._witness.partition)
        self._execute = bind(Adaptive.step, memory=coupled, flagged=self._witness.inspect)

    @property
    def last(self):
        return self._witness.last

    def step(self, k, v, chosen, *, forget=None, write=None):
        return self._execute(self, k, v, chosen, forget=forget, write=write)
