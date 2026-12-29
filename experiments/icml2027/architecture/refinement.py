"""Linear-cost refinement of a prefix-conditioned block of latent slots."""

import math

import torch
from torch import nn
from torch.nn import functional as F

import model as block
from .memory import advance


def row_seeds(seeds, batch, device):
    if seeds is None:
        seeds = 42
    values = torch.as_tensor(seeds, device=device, dtype=torch.long)
    if values.numel() == 1:
        return values.reshape(1).expand(batch)
    if values.shape not in ((batch,), (batch, 1)):
        raise ValueError("use one seed per logical row")
    return values.reshape(batch)


def gaussian(x, seeds, block_offset):
    """Stateless Gaussian noise. Counters address absolute slots within each row."""
    b, s, t, d = x.shape
    rows = row_seeds(seeds, b, x.device)
    count = torch.arange(s * t * d, device=x.device, dtype=torch.long) + block_offset * t * d
    z = (count[None, :] + (rows[:, None] & 0xFFFFFFFF) * 0x1E35A7BD) & 0xFFFFFFFF
    for _ in range(2):
        z = ((z ^ (z >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    z = z ^ (z >> 16)
    u = ((z & 0xFFFFFF).float() + 0.5) * (2.0 / 2**24) - 1.0
    return (math.sqrt(2.0) * torch.erfinv(u.clamp(-0.99999988, 0.99999988))).view_as(x)


class Cell(nn.Module):
    """One shared block-local linear mixer. It has no write access to token memory."""

    def __init__(self, width, diffusion):
        super().__init__()
        self.in_norm = block.RMS(width)
        self.cond = block.linear(width, width)
        self.qkv = block.linear(width, 3 * width)
        self.out = block.linear(width, width)
        self.mid = block.RMS(width)
        self.up = block.linear(width, 4 * width)
        self.down = block.linear(2 * width, width)
        self.clock = block.linear(2, width) if diffusion else None
        self.gate = None if diffusion else nn.Parameter(torch.full((width,), -1.0))

    def forward(self, z, cond, angle):
        x = z + self.cond(cond)
        if self.clock is not None:
            time = x.new_tensor([math.sin(angle), math.cos(angle)])
            x = x + self.clock(time)
        q, k, v = self.qkv(self.in_norm(x)).chunk(3, -1)
        # Associative, normalized positive feature attention over the 32 slots.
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


class Refinement(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = c.latent_width or max(2, min(256, c.d_model // 8 * 2))
        self.cfg = c
        self.project = block.linear(c.d_model, w)
        self.exact = block.linear(c.kv_heads * c.dh, w)
        self.output = block.linear(w, c.d_model)
        self.norm = block.RMS(w)
        diffusion = c.refinement == "diffusion"
        self.cells = nn.ModuleList(Cell(w, diffusion) for _ in range(1 if c.tied else c.rounds))
        if c.location == "persistent":
            self.commit_clean = block.linear(c.d_model, w)
            self.forget = nn.Parameter(torch.zeros(w))
        if diffusion:
            # A frozen, deterministic target projection supports transfer between widths.
            gen = torch.Generator(device="cpu").manual_seed(7489)
            basis = torch.randn(c.teacher_dim or c.d_model, w, generator=gen, device="cpu")
            self.register_buffer("target_basis", F.normalize(basis, dim=0), persistent=False)

    def advance(self, past, clean, proposals):
        """Commit exactly one affine carry update per completed clean block."""
        update = torch.tanh(self.commit_clean(clean.mean(2)).float() + proposals)
        if past is None:
            past = torch.zeros_like(update[:, :1])
        decay = (0.8 + 0.199 * torch.sigmoid(self.forget.float())).expand_as(update)
        acc = advance(past, (1 - decay) * update, decay)
        return acc[:, :-1], acc[:, -1:].clone()

    def forward(self, plan, bank, clean, past, seeds, offset, teacher, rounds=None):
        c = self.cfg
        _, _, values, ok, _ = bank
        exact = (values * ok[:, :, None, :, None]).sum(3) / ok.sum(-1).clamp_min(1)[
            :, :, None, None
        ]
        cond = self.project(plan) + self.exact(exact.flatten(2)).unsqueeze(2)
        steps = c.rounds if rounds is None else rounds
        if steps not in (1, 2, 4, 8) or (not c.tied and steps != c.rounds):
            raise ValueError("extrapolation requires tied cells and rounds=1,2,4,8")
        latent = cond
        aux = cond.new_zeros(cond.size(0), dtype=torch.float32)
        diffusion = c.refinement == "diffusion"
        target = None
        if diffusion:
            noise = gaussian(cond, seeds, offset)
            latent = noise
            if teacher is not None:
                with torch.no_grad(), block.fp32(teacher):
                    target = F.rms_norm(
                        teacher.detach().float() @ self.target_basis.float(),
                        (cond.size(-1),),
                        eps=1e-6,
                    )
        delta = math.pi / (2 * steps)
        for r in range(steps):
            cell = self.cells[0 if c.tied else r]
            angle = (steps - r) * delta
            change = cell(latent, cond, angle)
            if diffusion:
                # Rotate (z_theta, v_theta) down the cosine path to theta-delta.
                latent = math.cos(delta) * latent - math.sin(delta) * change.float()
                if target is not None:
                    # Clean targets are used in this disjoint loss branch alone.
                    sn, cs = math.sin(angle), math.cos(angle)
                    noisy = cs * target + sn * noise
                    velocity = cs * noise - sn * target
                    estimated = cell(noisy, cond, angle)
                    aux = aux + (estimated.float() - velocity).square().mean((1, 2, 3)) / steps
            else:
                latent = change
        carry = proposals = None
        if c.location == "persistent":
            # Prefix-only proposals and completed clean tokens determine writes.
            # Reading the exclusive carry here permits one parallel scan for the segment.
            proposals = latent.mean(2).float()
            previous, carry = self.advance(past, clean, proposals)
            latent = latent + previous.unsqueeze(2)
        return plan + self.output(self.norm(latent)), carry, proposals, aux
