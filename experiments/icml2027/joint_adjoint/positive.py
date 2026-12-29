"""Independent FP64 exclusion check for multi-cut adjoints including gate factors."""

import math
from types import SimpleNamespace

import torch

import model
from architecture import memory
from numerics.exclusion import feature, replay as positive, workload

from .operator import same_bits
from .trial import replay

POLICIES = {
    "additive": ("k", "v"),
    "forget": ("k", "v", "forget"),
    "write": ("k", "v", "write"),
    "gated": ("k", "v", "forget", "write"),
}


def relative(x, y):
    return float((x.double() - y).norm() / y.norm().clamp_min(1e-24))


def gradient(state, inputs, retain_graph=False):
    g = torch.Generator().manual_seed(3470)
    probe = torch.randn(state.shape, generator=g)
    return torch.autograd.grad((state * probe).sum(), inputs, retain_graph=retain_graph)


def mixed(state, q, rk, rv, local, p, reference=False):
    """Independent combined partition uses the same fixed calibration and 80 slots."""
    keys, values = [torch.cat((a, b.to(a)), 3) for a, b in zip((rk, rv), local, strict=True)]
    bias = 0.5 + math.log(min(1, 80 / ((p - 3) * 16)))
    if not reference:
        return model.read_partition(
            q,
            state,
            keys,
            values,
            torch.ones(1, 1, 80, dtype=torch.bool),
            torch.full_like(q[..., :1], bias),
            torch.ones(1, 1, dtype=torch.bool),
        )[0]
    grouped = q.reshape(1, 1, 1, -1, 64)
    linear = feature(grouped) @ state
    scores = ((grouped @ keys.transpose(-1, -2)) / 8).exp()
    return (
        (scores @ values + math.exp(bias) * linear[..., :-1])
        / (scores.sum(-1, keepdim=True) + math.exp(bias) * linear[..., -1:])
    ).reshape_as(q)


def segmented(policy, inputs, chosen, p, mode, query, local):
    k, v, f, w = inputs
    chunk = 2 if p < 8 else 8
    keys = values = past = None
    with replay(policy) as trial:
        for i in range(0, p + 2, chunk):
            sl = slice(i, i + chunk)
            keys = trial.append(keys, k[:, sl])
            values = trial.append(values, v[:, sl])
            scan = memory.scan(
                model.state_of(k[:, sl], v[:, sl]),
                f[:, sl] if "forget" in POLICIES[mode] else None,
                w[:, sl] if "write" in POLICIES[mode] else None,
                past,
            )
            past = SimpleNamespace(
                full=scan.final, prior=scan.prior, history=scan.history, delay=scan.delay
            )
        # The final two committed pages are both beyond this read.
        result = memory.partition(scan, torch.tensor([p]), chosen, keys, values, "surviving")
        state, rk, rv, valid, bg = result
        ids = [p - 1, *chosen.flatten().tolist()]
        for t, bank in ((k, rk), (v, rv)):
            same_bits(t[:, ids].transpose(1, 2).flatten(2, 3)[:, None], bank)
        assert valid.all() and bg.item() == (p - 3) * 16
        grads = gradient(state, active(inputs, mode), True)
        answer = mixed(state, query, rk, rv, local, p)
        derivatives = gradient(answer, (*active(inputs, mode), query))
        assert all(not g[:, p:].count_nonzero() for g in derivatives[:-1])
        assert all(not g[:, p:].count_nonzero() for g in grads)
        return state.detach(), grads, scan.old[..., -1].detach(), answer.detach(), derivatives


def active(inputs, mode):
    return tuple(
        x for x, key in zip(inputs, POLICIES["gated"], strict=True) if key in POLICIES[mode]
    )


def stress(case, mode="gated", seed=341):
    if mode not in POLICIES:
        raise ValueError("unknown gate policy")
    p, selected, k, v, q, f, w, *local = workload(case, seed)
    # The staged probe uses BF16-quantized inputs with FP32 derivatives.
    # Differentiate also with respect to the enabled post-sigmoid gate factors.
    if "forget" not in POLICIES[mode]:
        f = torch.ones_like(f)
    if "write" not in POLICIES[mode]:
        w = torch.ones_like(w)
    inputs = [x.float().requires_grad_() for x in (k, v, f, w)]
    chosen = torch.tensor(selected).view(1, 1, 2)
    q = q.float().requires_grad_()
    base = segmented("native", inputs, chosen, p, mode, q, local)
    for policy in ("kv", "joint"):
        same_bits(base, segmented(policy, inputs, chosen, p, mode, q, local))
    state, grads, scale, answer, derivatives = base
    full = [x.detach().double().requires_grad_() for x in inputs]
    truth = positive(*full, p, selected, torch.float64)
    refgrad = gradient(truth, active(full, mode), True)
    ids = [p - 1, *selected]
    exact = [x[:, ids].transpose(1, 2).flatten(2, 3)[:, None] for x in full[:2]]
    q64 = q.detach().double().requires_grad_()
    target_read = mixed(truth, q64, *exact, local, p, reference=True)
    truth_deriv = gradient(target_read, (*active(full, mode), q64))
    query = q.detach().float().reshape(1, 1, 1, -1, 64)
    mass = (model.phi(query) @ state)[..., -1]
    target = (feature(query.double()) @ truth.detach())[..., -1]
    assert (target > 0).all()
    errors = {
        name: relative(g, r)
        for name, g, r in zip(
            POLICIES[mode],
            grads,
            refgrad,
            strict=True,
        )
    }
    return dict(
        case=case,
        policy=mode,
        archive_exact=True,
        gradient_relative=errors,
        mixed_read_max_abs=float((answer - target_read.detach()).abs().max()),
        mixed_gradient_relative=relative(
            torch.cat([g.flatten() for g in derivatives]),
            torch.cat([g.flatten() for g in truth_deriv]),
        ),
        mixed_gradient_max_abs={
            name: float((a - b).abs().max())
            for name, a, b in zip((*POLICIES[mode], "q"), derivatives, truth_deriv, strict=True)
        },
        query_mass_max_relative=float(((mass - target) / target).abs().max()),
        state_relative=relative(state, truth.detach()),
        query_mass_relative=relative(mass, target),
        min_mass=float(mass.min()),
        min_reference_mass=float(target.min()),
        flagged=int((state[..., -1] <= scale.abs() * 16 * torch.finfo(torch.float32).eps).sum()),
    )
