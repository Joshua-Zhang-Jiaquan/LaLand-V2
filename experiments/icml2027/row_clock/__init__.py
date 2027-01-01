"""Opt-in, per-row materialization of the predictive student's constant inputs."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import math
from threading import get_ident
from types import MethodType

import torch
from torch.nn import functional as F

from architecture import refinement
from confirmation_training.binding import bind
import state_device
from state_loop import model
from stream_cast.candidate import identity, require

__all__ = ["Counts", "reuse", "row_scope"]
block = refinement.block


@dataclass
class Counts:
    """Forward and replay count clock projections. Builds count host-value constructors."""

    forward: int = 0
    replay: int = 0
    gaussians: int = 0
    clock_builds: int = 0
    seed_builds: int = 0


def _cell(self, z, cond, angle, *, clock_input):
    """Cell.forward with only the clock input expression replaced. See the AST check."""
    x = z + self.cond(cond)
    if self.clock is not None:
        time = clock_input(x, angle)
        x = x + self.clock(time)
    q, k, v = self.qkv(self.in_norm(x)).chunk(3, -1)
    with block.fp32(q):
        q = F.softmax(q.float(), -1)
        k = F.softmax(k.float(), -2)
        y = q @ (k.transpose(-1, -2) @ v.float())
    x = x + self.out(y.to(x.dtype))
    a, b = self.up(self.mid(x)).chunk(2, -1)
    update = self.down(F.silu(a) * b)
    if self.gate is not None:
        return z + torch.sigmoid(self.gate) * update
    return update


class _Row:
    def __init__(self, net, enabled):
        self.req = state_device._student(net)
        self.lease = net._lease
        self.net = net
        self.enabled = enabled
        self.counts = Counts()
        self.owner = get_ident()
        self.values = {}
        self.seed = None
        self.active = True
        self.noisy = net.cfg.dynamics == "ddim"
        n = net.cfg.rounds
        self.angles = tuple((n - i) * (math.pi / (2 * n)) for i in range(n))
        self.cuts = len(range(0, self.req.width, self.req.segment))
        require(
            type(enabled) is bool
            and net._in_row
            and net.training
            and self.lease is not None
            and not self.lease.entered
            and torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled(),
            "expected a fresh state_device training row and boolean cache setting",
        )

    def _phase(self):
        require(
            self.active
            and self.net._in_row
            and self.net._lease is self.lease
            and self.lease.entered
            and self.lease.counts.backward == 0
            and torch.is_grad_enabled()
            and torch.is_autocast_enabled(self.req.device.type)
            and torch.get_autocast_dtype(self.req.device.type) == torch.bfloat16
            and not torch.is_autocast_cache_enabled(),
            "expected a live BF16 row",
        )
        state_device.current(self.req.device)
        # Backward can use an autograd worker thread.
        replay = self.lease.forward_done
        require(self.lease.ce_backward if replay else get_ident() == self.owner, "wrong row phase")
        return replay

    def _read(self, key):
        value, stamp = self.values[key]
        require(identity(value) == stamp and not value.requires_grad, "mutated row constant")
        return value

    def _remember(self, key, value):
        if self.enabled:
            self.values[key] = value, identity(value)
        return value

    def clock_input(self, x, angle):
        replay = self._phase()
        c = self.counts
        i = c.replay if replay else c.forward
        require(
            x.device == self.req.device
            and x.dtype == torch.float32
            and angle == self.angles[i % len(self.angles)],
            "changed clock dtype, device or angle order",
        )
        if replay:
            c.replay += 1
        else:
            c.forward += 1
        if angle in self.values:
            return self._read(angle)
        require(not replay or not self.enabled, "uncached angle at replay")
        c.clock_builds += 1
        return self._remember(angle, x.new_tensor([math.sin(angle), math.cos(angle)]))

    def row_seeds(self, seeds, batch, device):
        replay = self._phase()
        require(
            self.noisy
            and type(seeds) is list
            and len(seeds) == batch == 1
            and type(seeds[0]) is int
            and device == self.req.device,
            "expected one D student seed",
        )
        if self.seed is None:
            require(not replay, "missing forward seed")
            self.seed = seeds[0]
        require(self.seed == seeds[0], "seed changed within row")
        self.counts.gaussians += 1
        if "seed" in self.values:
            return self._read("seed")
        require(not replay or not self.enabled, "uncached seed at replay")
        self.counts.seed_builds += 1
        return self._remember("seed", refinement.row_seeds(seeds, batch, device))

    def finish(self):
        lease, c = self.lease, self.counts
        repeats = 1 if self.enabled else 2 * self.cuts
        require(
            self.net._lease is lease
            and lease.forward_done
            and lease.ce_backward
            and lease.counts.backward == 1
            and c.forward == c.replay == self.cuts * len(self.angles)
            and c.gaussians == 2 * self.cuts * self.noisy
            and c.clock_builds == repeats * len(self.angles)
            and c.seed_builds == repeats * self.noisy,
            "incomplete row, backward or clock coverage",
        )
        for key in self.values:
            self._read(key)


@contextmanager
def reuse(net, *, enabled=True):
    """Enter inside state_device.row_scope before one forward and its full backward."""
    row = _Row(net, enabled)
    reader = net.refiner
    require(
        type(reader) is model.StateReader
        and len(reader.cells) == 1
        and type(reader.cells[0]) is refinement.Cell
        and reader.cells[0].clock is not None
        and model.gaussian is refinement.gaussian
        and all("forward" not in vars(m) and m.training for m in (reader, reader.cells[0])),
        "expected an unmodified predictive reader and clock cell",
    )
    cell = reader.cells[0]
    # Preserve all Gaussian counter arithmetic, including the absolute block offset.
    noise = bind(model.gaussian, row_seeds=row.row_seeds)
    visit = MethodType(bind(model.StateReader.forward, gaussian=noise), reader)
    step = partial(_cell, cell, clock_input=row.clock_input)
    try:
        reader.forward = visit
        cell.forward = step
        yield row.counts
        require(reader.forward is visit and cell.forward is step, "replaced row methods")
        row.finish()
    finally:
        row.active = False
        row.values.clear()
        row.net = row.lease = None
        if vars(cell).get("forward") is step:
            del cell.forward
        if vars(reader).get("forward") is visit:
            del reader.forward


@contextmanager
def row_scope(net, *, enabled=True):
    """Drop-in scope yielding state_device's existing vocabulary counters."""
    with state_device.row_scope(net) as head, reuse(net, enabled=enabled):
        yield head
