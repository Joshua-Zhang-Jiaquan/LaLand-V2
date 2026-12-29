"""Explicit slot and temporal equations for independent FP64 state-loop checks."""

import math
import torch
from architecture.refinement import gaussian

from .online import build
from .recurrence import error


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def dense_cell(cell, z, cond, angle):
    x = z + cond @ cell.cond.weight.double().T
    if cell.clock is not None:
        clock = x.new_tensor([math.sin(angle), math.cos(angle)])
        x = x + clock @ cell.clock.weight.double().T
    features = rms(x) * cell.in_norm.weight.double()
    q, k, v = (features @ cell.qkv.weight.double().T).chunk(3, -1)
    # Materialize all slot-to-slot weights instead of using an associative contraction.
    scores = q.softmax(-1) @ k.softmax(-2).transpose(-1, -2)
    x = x + (scores @ v) @ cell.out.weight.double().T
    ff = (rms(x) * cell.mid.weight.double()) @ cell.up.weight.double().T
    a, b = ff.chunk(2, -1)
    delta = (a * a.sigmoid() * b) @ cell.down.weight.double().T
    return delta if cell.gate is None else z + cell.gate.double().sigmoid() * delta


def explicit(module, inputs, valid, seed, offset):
    plan, values, clean, initial, teacher = [x.double() for x in inputs]
    count = valid.sum(-1).clamp_min(1)
    context = (
        values.masked_fill(~valid[:, :, None, :, None], 0.0).sum(3).flatten(2) / count[..., None]
    )
    cond = plan @ module.project.weight.double().T
    cond = cond + (context @ module.exact.weight.double().T).unsqueeze(2)
    cfg = module.cfg
    diffusing = cfg.refinement == "diffusion"
    latent = cond
    aux = cond.new_zeros(len(plan))
    if diffusing:
        # Give the reference the same noise realizations, requested per block.
        noise = torch.cat(
            [gaussian(cond[:, i : i + 1], seed, offset + i) for i in range(cond.size(1))], 1
        ).double()
        target = rms(teacher.detach() @ module.target_basis.double())
        latent = noise
    step = math.pi / (2 * cfg.rounds)
    for j in range(cfg.rounds):
        cell = module.cells[0 if cfg.tied else j]
        angle = math.pi / 2 - j * step
        change = dense_cell(cell, latent, cond, angle)
        if diffusing:
            latent = math.cos(step) * latent - math.sin(step) * change
            c, s = math.cos(angle), math.sin(angle)
            estimate = dense_cell(cell, c * target + s * noise, cond, angle)
            gold = c * noise - s * target
            aux = aux + (estimate - gold).square().flatten(1).mean(-1) / cfg.rounds
        else:
            latent = change
    final = proposal = None
    if cfg.location == "persistent":
        # Only the final read uses the incoming carry. The proposal and the
        # auxiliary velocity terms remain independent of the historical carry.
        proposal = latent.mean(2)
        decay = 0.8 + 0.199 * module.forget.double().sigmoid()
        vector = initial
        read = []
        for j in range(latent.size(1)):
            read.append(latent[:, j] + vector)
            update = clean[:, j].mean(1) @ module.commit_clean.weight.double().T
            vector = decay * vector + (1 - decay) * (update + proposal[:, j]).tanh().unsqueeze(1)
        final = vector
        latent = torch.stack(read, 1)
    answer = plan + (rms(latent) * module.norm.weight.double()) @ module.output.weight.double().T
    return answer, final, proposal, aux


def compare(key):
    model = build(key)
    cfg = model.cfg
    module = model.refiner
    g = torch.Generator().manual_seed(7487)

    def tensor(*dims):
        return torch.randn(*dims, generator=g, requires_grad=True)

    b, s, t, d, w = 2, 5, 32, cfg.d_model, module.project.out_features
    inputs = (
        tensor(b, s, t, d),
        tensor(b, s, cfg.kv_heads, 48, cfg.dh),
        tensor(b, s, t, d),
        tensor(b, 1, w),
        tensor(b, s, t, d),
    )
    plan, values, clean, initial, teacher = inputs
    valid = torch.arange(48) < torch.tensor([0, 16, 32, 48, 48])[None, :, None]
    valid = valid.expand(b, -1, -1)
    bank = (None, None, values, valid, None)
    seed = (199, 200)
    offset = 97
    latent = cfg.refinement == "diffusion"
    persistent = cfg.location == "persistent"
    calls = []
    handles = [
        cell.register_forward_hook(lambda cell, args, out: calls.append(id(cell)))
        for cell in module.cells
    ]
    try:
        actual = module(
            plan,
            bank,
            clean,
            initial if persistent else None,
            seed,
            offset,
            teacher if latent else None,
        )
    finally:
        for h in handles:
            h.remove()
    assert len(calls) == cfg.rounds * (2 if latent else 1)
    assert len(set(calls)) == (1 if cfg.tied else cfg.rounds)
    expected = explicit(module, inputs, valid, seed, offset)
    if persistent:
        assert (
            torch.autograd.grad(actual[2].sum(), initial, allow_unused=True, retain_graph=True)[0]
            is None
        )
    vector = lambda z: torch.cat([item.double().flatten() for item in z if item is not None])
    result = error(vector(actual).detach(), vector(expected).detach())
    probe = torch.randn(vector(actual).numel(), generator=g, dtype=torch.float64)

    def vjp(y):
        grad = torch.autograd.grad(
            (vector(y) * probe).sum(), (*inputs, *module.parameters()), allow_unused=True
        )
        assert grad[4] is None
        assert all(tensor is not None for tensor in grad[5:])
        return grad

    observed, gold = vjp(actual), vjp(expected)
    assert all((v is None) == (u is None) for v, u in zip(observed, gold, strict=True))
    return dict(
        output=result,
        grad=error(vector(observed), vector(gold)),
        calls=len(calls),
        distinct_cells=len(set(calls)),
    )
