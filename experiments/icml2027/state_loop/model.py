"""One prefix read, a shared state transition, and one autoregressive decode."""

from dataclasses import dataclass, asdict
import math

import torch
from torch import nn

import model as block
from architecture.refinement import Cell, gaussian
from cycle_two.reader import Reader, rms
from cycle_three import model as aligned
from iterative.reader import feedback_enabled, flatten_heads, linear_read

ARMS = ("P1", "P2", "D1", "D2")


@dataclass(frozen=True)
class Config(aligned.Config):
    # All arms use the existing frozen-target loss interface, called
    # 'diffusion' in architecture.network. This field identifies the dynamics.
    dynamics: str = "residual"


def preset(arm, size="200m"):
    if arm not in ARMS:
        raise ValueError("unknown predictive state comparison")
    noisy = arm.startswith("D")
    base = aligned.preset("HD" if noisy else "HT", size)
    return Config(
        **{
            **asdict(base),
            "hierarchy": False,
            "rounds": int(arm[-1]),
            "query_mode": "fixed",
            "dynamics": "ddim" if noisy else "residual",
        }
    )


class StateReader(Reader):
    def __init__(self, c):
        super().__init__(c)
        if not (
            c.teacher_supervision
            and c.query_mode == "fixed"
            and c.dynamics == ("ddim" if c.latent_noise else "residual")
        ):
            raise ValueError("inconsistent state recipe")
        self.cells = nn.ModuleList([Cell(self.project.out_features, diffusion=True)])
        self.cells.apply(block.LaLaLanD._init)

    def condition(self, plan, bank, offset):
        # As in F1, both the linear query and the pointer are fixed before
        # the first state transition. No slot in the live block is read here.
        c = self.cfg
        state, _, values, valid, count = bank
        project = rms(self.project(plan))
        source = rms(project + project + self.slot)
        rot = block.LaLaLanD.rotation(self, plan, offset * c.block_size)

        def heads(x):
            return x.unflatten(-1, (c.kv_heads, c.dh)).transpose(2, 3)

        q = heads(self.query(source))
        linear = linear_read(block.rope_rms(q, rot), state, count)
        keys = rms(heads(self.key(flatten_heads(values))))
        mask = valid[:, :, None, None, :]
        with block.fp32(q):
            scores = (rms(q) @ keys.transpose(-1, -2)) / math.sqrt(c.dh)
            probs = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1)
            exact = probs.masked_fill(~mask, 0.0) @ values.float()
        u, v, p = self.gates(source).float().sigmoid().chunk(3, -1)
        cond = (
            project
            + u * rms(self.readout(flatten_heads(linear)))
            + v * rms(self.exact(flatten_heads(exact)))
        )
        bias = p * scores[..., c.page_size :].sum(2) / math.sqrt(c.kv_heads)
        return cond, bias

    def forward(self, plan, bank, clean, past, seeds, offset, teacher, rounds=None):
        steps = self.cfg.rounds if rounds is None else rounds
        if type(steps) is not int or steps not in (1, 2):
            raise ValueError("one or two state updates")
        cond, bias = self.condition(plan, bank, offset)
        noisy = self.cfg.dynamics == "ddim"
        initial = gaussian(cond, seeds, offset) if noisy else torch.zeros_like(cond)
        z = initial
        delta = math.pi / (2 * steps)
        aux = plan.new_zeros(len(plan), dtype=torch.float32)
        if teacher is not None:
            with torch.no_grad(), block.fp32(teacher):
                target = rms(teacher.detach().float() @ self.target_basis.float())
        for i in range(steps):
            angle = (steps - i) * delta
            source = z if feedback_enabled.get() else initial
            velocity = self.cells[0](source, cond, angle).float()
            if noisy:
                # Rotate the noisy state towards the clean endpoint in v coordinates.
                estimate = math.cos(angle) * source - math.sin(angle) * velocity
                z = math.cos(delta) * source - math.sin(delta) * velocity
            else:
                estimate = source + (steps - i) / steps * velocity
                z = source + velocity / steps
            if teacher is not None:
                aux = aux + (estimate - target).square().mean((1, 2, 3)) / steps
        return (plan + self.output(self.norm(z)), bias), None, None, aux


def make(arm, size="200m"):
    cfg = preset(arm, size)
    model = aligned.Model(cfg)
    model.refiner = StateReader(cfg)
    return model.float()
