"""Round A latent updates over one immutable, already partitioned S30 bank."""

import math
from contextvars import ContextVar
from copy import deepcopy

import model as block
import torch
import torch.nn.functional as F
from architecture.refinement import Cell, gaussian
from torch import nn

feedback_enabled = ContextVar("feedback_enabled", default=True)


def linear_read(query, state, count):
    """Read one query per KV head and slot, with no contribution from empty states."""
    with block.fp32(query):
        raw = block.phi(query) @ state.float()
        mass = raw[..., -1:]
        present = (count > 0)[:, :, None, None, None] & (mass > 0)
        numerator = torch.where(present, raw[..., :-1], 0.0)
        denominator = torch.where(present, mass, 1.0)
        return numerator / denominator.clamp_min(1e-12)


def slot_read(query, keys, values, valid):
    """Attend only to slots in the three exact pages already fetched for this block."""
    with block.fp32(query):
        score = (query.float() @ keys.float().transpose(-1, -2)) / math.sqrt(query.size(-1))
        mask = valid[:, :, None, None, :]
        # A finite sentinel makes all-invalid rows safe before the final zeroing.
        prob = score.masked_fill(~mask, torch.finfo(score.dtype).min).softmax(-1)
        return prob.masked_fill(~mask, 0.0) @ values.float()


def flatten_heads(x):
    return x.transpose(2, 3).flatten(3)


class Reader(nn.Module):
    """A block-local reader with no write, lookup or access to current clean tokens."""

    def __init__(self, c):
        super().__init__()
        self.cfg = c
        w = c.latent_width or max(2, min(256, c.d_model // 8 * 2))
        h = c.kv_heads * c.dh
        self.project = block.linear(c.d_model, w)
        self.exact = block.linear(h, w)
        self.output = block.linear(w, c.d_model)
        self.norm = block.RMS(w)
        self.cells = nn.ModuleList([Cell(w, diffusion=False)])
        self.query = block.linear(w, h)
        self.readout = block.linear(h, w)
        self.balance = block.linear(w, 2) if getattr(c, "split_memory", False) else None
        self.apply(block.LaLaLanD._init)
        if not c.tied:
            self.cells.extend(deepcopy(self.cells[0]) for _ in range(c.rounds - 1))
        if c.teacher_supervision:
            gen = torch.Generator(device="cpu").manual_seed(7489)
            basis = torch.randn(c.teacher_dim or c.d_model, w, generator=gen, device="cpu")
            self.register_buffer(
                "target_basis",
                F.normalize(basis, dim=0).to(self.project.weight.device),
                persistent=False,
            )

    @classmethod
    def from_baseline(cls, c, original_refiner):
        """Transfer the common S30 initialization, including the gate, to every cell."""
        reader = cls(c)
        for name in ("project", "exact", "output", "norm"):
            getattr(reader, name).load_state_dict(getattr(original_refiner, name).state_dict())
        for cell in reader.cells:
            cell.load_state_dict(original_refiner.cells[0].state_dict())
        return reader

    def forward(
        self, plan, bank, clean, past, seeds, offset, teacher, rounds=None, *, feedback=True
    ):
        c = self.cfg
        steps = c.rounds if rounds is None else rounds
        if steps not in (1, 2, 4) or (not c.tied and steps != c.rounds):
            raise ValueError("use 1, 2 or 4 reads and preserve untied depth")
        state, keys, values, valid, count = bank
        projected = self.project(plan)
        pooled = None
        if c.evidence_readout == "pooled":
            with block.fp32(values):
                masked = values.float().masked_fill(~valid[:, :, None, :, None], 0.0)
                denom = valid.sum(-1).clamp_min(1)[:, :, None, None]
                mean = masked.sum(3) / denom
                if self.balance is not None:
                    recent_mean = masked[:, :, :, :16].sum(3) / denom
            pooled = self.exact(mean.flatten(2)).unsqueeze(2)
            if self.balance is not None:
                recent = self.exact(recent_mean.flatten(2)).unsqueeze(2)

        target = None
        aux = plan.new_zeros(len(plan), dtype=torch.float32)
        if teacher is not None:
            if not c.teacher_supervision:
                raise ValueError("unexpected teacher")
            with torch.no_grad(), block.fp32(teacher):
                target = F.rms_norm(
                    teacher.detach().float() @ self.target_basis.float(),
                    (projected.size(-1),),
                    eps=1e-6,
                )

        # Both supervised arms share the historical diffusion teacher interface.
        diffusion = c.latent_noise > 0
        latent = gaussian(projected, seeds, offset) * c.latent_noise if diffusion else projected
        initial = latent
        evolve = c.query_mode == "evolving" and feedback and feedback_enabled.get()
        rot = block.LaLaLanD.rotation(self, plan, offset * c.block_size)
        delta = math.pi / (2 * steps)
        for i in range(steps):
            # Fixed queries repeat the same contractions, keeping their compute matched.
            source = latent if evolve else initial
            raw = self.query(F.rms_norm((source + projected).float(), (source.size(-1),), eps=1e-6))
            query = block.rope_rms(raw.unflatten(-1, (c.kv_heads, c.dh)).transpose(2, 3), rot)
            context = (
                raw
                if c.query_mode == "projection"
                else flatten_heads(linear_read(query, state, count))
            )
            exact = pooled
            if exact is None:
                exact = self.exact(flatten_heads(slot_read(query, keys, values, valid)))
            background = self.readout(context)
            if self.balance is not None:
                # The latest page is first. Both retrieved pages belong with the
                # distant background. Unit gates reproduce the unsplit read.
                recent_gate, distant_gate = (2 * self.balance(source).float().sigmoid()).chunk(
                    2, -1
                )
                exact = exact * distant_gate + recent * (recent_gate - distant_gate)
                background = background * distant_gate
            cond = projected + exact + background
            cell = self.cells[0 if c.tied else i]
            # Give the memory residual a direct gated path to the next query.
            estimate = cell(latent, cond, None).float() + cell.gate.float().sigmoid() * background
            if target is not None:
                aux = aux + (estimate - target).square().mean((1, 2, 3)) / steps
            if diffusion and i + 1 < steps:
                # Deterministic DDIM with clean-state prediction on a cosine path.
                # The inferred noise is the residual of the live state, never the teacher.
                angle = (steps - i) * delta
                noise = (latent - math.cos(angle) * estimate) / math.sin(angle)
                latent = math.cos(angle - delta) * estimate + math.sin(angle - delta) * noise
            else:
                latent = estimate
        return plan + self.output(self.norm(latent)), None, None, aux
