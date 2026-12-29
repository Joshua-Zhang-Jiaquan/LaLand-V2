"""Paired native vs bounded exclusion checks. No training or data inputs."""

import json
import torch

import model
from joint_adjoint.operator import same_bits
from joint_adjoint.positive import gradient, mixed, relative
from numerics.exclusion import feature, replay, workload
from .checked import stream

SEED = 341


def fixture(kind, seed):
    if kind not in ("one-older", "both-older"):
        return workload(kind, seed)
    # Preserve the opposed key directions while moving strong promoted
    # writes outside one or both bounded suffixes. All selections remain causal.
    _, _, k, v, q, f, w, *local = workload("adversarial", seed)
    p, ids = (6, [4, 2]) if kind == "one-older" else (8, [3, 2])

    def expand(x):
        return x[:, :1].expand(-1, p + 2, -1, -1, -1).clone()

    keys = expand(k)
    writes = expand(w)
    keys[:, ids] = k[:, 1:3]
    writes[:, ids] = w[:, 1:3]
    g = torch.Generator().manual_seed(seed + 83)
    vals = torch.randn(keys.shape, generator=g).bfloat16()
    return p, ids, keys, vals, q, expand(f), writes, *local


def derivatives(state, exact, query, local, p, params, reference=False):
    raw = gradient(state, params, True)
    answer = mixed(state, query, *exact, local, p, reference=reference)
    adj = gradient(answer, (*params, query), retain_graph=not reference)
    assert all(g[:, p:].count_nonzero() == 0 for g in (*raw, *adj[:-1]))
    assert all(torch.isfinite(x).all() for x in (*raw, *adj, answer, state))
    return state.detach(), raw, answer.detach(), adj


def run_case(kind, mode, width):
    p, ids, k, v, q, f, w, *local = fixture(kind, SEED)
    if mode not in ("additive", "gated"):
        raise ValueError("paired additive and gated only")
    active = mode == "gated"
    if not active:
        f, w = torch.ones_like(f), torch.ones_like(w)

    def params(dtype):
        return tuple(x.to(dtype).detach().requires_grad_() for x in (k, v, f, w, q))

    k64, v64, f64, w64, q64 = params(torch.float64)
    target = replay(k64, v64, f64, w64, p, ids, torch.float64)
    exact = [x[:, [p - 1, *ids]].transpose(1, 2).flatten(2, 3)[:, None] for x in (k64, v64)]
    truth = derivatives(
        target, exact, q64, local, p, (k64, v64, f64, w64) if active else (k64, v64), True
    )
    k32, v32, f32, w32, q32 = params(torch.float32)
    data = (k32, v32, f32 if active else None, w32 if active else None)
    selected = torch.full((1, p // 2 + 1, 2), -1, dtype=torch.long)
    selected[:, -1] = torch.tensor(ids)
    out, _ = stream(data, selected, width, cut=2 if p < 16 else 8)
    native, positive, rk, rv, valid, bg, used = (x[:, -1:] for x in out)
    assert valid.all() and bg.item() == (p - 3) * 16
    same_bits([z.float() for z in exact], [rk, rv])
    query = q32.detach().reshape(1, 1, 1, -1, 64)
    mass64 = (feature(query.double()) @ truth[0])[..., -1]
    assert (mass64 > 0).all()
    results = {}
    compared = []
    for label, x in (("native", native), ("suffix", positive)):
        got = derivatives(x, (rk, rv), q32, local, p, data if active else (k32, v32))
        compared.append(got)
        mass = (model.phi(query) @ got[0])[..., -1]
        results[label] = dict(
            min_mass=float(mass.min()),
            max_mass_relative=float(((mass - mass64).abs() / mass64).max()),
            state_relative=relative(got[0], truth[0]),
            worst_state_derivative_relative=max(
                relative(a, b) for a, b in zip(got[1], truth[1], strict=True)
            ),
            mixed_read_max_abs=float((got[2] - truth[2]).abs().max()),
            mixed_derivative_relative=relative(
                torch.cat([z.flatten() for z in got[3]]), torch.cat([z.flatten() for z in truth[3]])
            ),
        )
    if not used.item():
        same_bits(*compared)
    return dict(
        fixture=kind,
        memory=mode,
        width=width,
        positive_used=bool(used.item()),
        reference_min_mass=float(mass64.min()),
        **results,
    )


def report():
    return dict(
        scope="synthetic FP32 post-gate derivatives after BF16 input quantization. Independent FP64 positive reference.",
        seed=SEED,
        torch_version=str(torch.__version__),
        training_authorized=False,
        trials=[
            run_case(k, m, w)
            for m in ("additive", "gated")
            for k in ("initial", "contrast", "adversarial", "one-older", "both-older")
            for w in (3, 4, 8)
        ],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, allow_nan=False, sort_keys=True))
