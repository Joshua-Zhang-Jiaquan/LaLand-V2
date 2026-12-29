"""Generated BF16-quantized fixtures, CPU FP32 candidate and independent FP64 omission."""

import json
import math

import torch

import model
from architecture import archive, memory
from numerics.exclusion import feature, replay, workload

from .scan import scan

BASE = 130127
KINDS = ("additive", "initial", "decay", "contrast", "adversarial")
GATES = {"additive": (), "forget": ("forget",), "write": ("write",), "gated": ("forget", "write")}


def _sample(kind, seed):
    if kind != "remote":
        return workload(kind, seed)
    p, _, k, v, q, f, w, *local = workload("contrast", seed)
    selected = [p - 9, p - 31]
    k.zero_()
    k[..., 0] = -8.0
    k[:, selected, ..., 0] = 8.0
    q.zero_()
    q[..., 0] = 8.0
    high = w[:, p - 2 : p - 1].clone()
    w.fill_(float(w[0, 0, 0, 0, 0]))
    w[:, selected] = high
    return p, selected, k, v, q, f, w, *local


def _relative(x, y):
    return float((x.double() - y).norm() / y.norm().clamp_min(1e-24))


def _gradients(out, active, probe, retain):
    return torch.autograd.grad((out * probe).sum(), active, retain_graph=retain)


def _run(case, policy, seed, path):
    p, chosen, key, value, query, f, w, lk, lv = _sample(case, seed)
    reference = path == "fp64"
    dtype = torch.float64 if reference else torch.float32
    k, v, q = (t.to(dtype).requires_grad_() for t in (key, value, query))
    f = f.to(dtype).requires_grad_() if "forget" in GATES[policy] else None
    w = w.to(dtype).requires_grad_() if "write" in GATES[policy] else None
    active = [t for t in (k, v, f, w) if t is not None]
    exact = [p - 1, *chosen]
    expected = [t[:, exact].transpose(1, 2).flatten(2, 3)[:, None] for t in (k, v)]
    if reference:
        dummy = k.new_ones(1, p + 2, 1, 128, 1)
        state = replay(
            k, v, dummy if f is None else f, dummy if w is None else w, p, chosen, dtype
        )
        rk, rv = expected
    else:
        per = model.state_of(k, v)
        pos = torch.tensor([p])
        sel = torch.tensor([[chosen]])
        keys, values = archive.Pages((k,)), archive.Pages((v,))
        if path == "native":
            history = memory.scan(per, f, w)
            # Retain the exact last-boundary tensors from the original full scan.
            logs = history.log_at_read
            last = history._replace(
                full=history.full[:, -1:],
                old=history.old[:, -1:],
                log_at_read=logs[:, -1:] if logs is not None else None,
            )
            state, rk, rv, ok, count = memory.partition(last, pos, sel, keys, values, "surviving")
        elif path == "tree":
            state, ids, count = scan(per, pos, sel, forget=f, write=w)
            assert ids[0, 0].tolist() == exact
            rk, rv = keys.token_read(ids), values.token_read(ids)
            ok = model.valid_tokens(ids, 16)
        else:
            raise ValueError("unknown estimate")
        assert ok.all() and int(count) == (p - 3) * 16
        assert torch.equal(rk, expected[0]) and torch.equal(rv, expected[1])
    # Same 48 historical and 32 local slots in both implementations.
    exact_k = torch.cat((rk, lk.to(dtype)), 3)
    exact_v = torch.cat((rv, lv.to(dtype)), 3)
    bias = 0.5 + math.log(min(1, 80 / ((p - 3) * 16)))
    group = q.view(1, 1, 1, -1, 64)
    if reference:
        linear = feature(group) @ state
        score = ((group @ exact_k.transpose(-1, -2)) / 8.0).exp()
        out = (
            (score @ exact_v + math.exp(bias) * linear[..., :-1])
            / (score.sum(-1, keepdim=True) + math.exp(bias) * linear[..., -1:])
        ).reshape_as(q)
    else:
        linear = model.phi(group) @ state
        out = model.read_partition(
            q,
            state,
            exact_k,
            exact_v,
            torch.ones(1, 1, 80, dtype=torch.bool),
            torch.full_like(q[..., :1], bias),
            torch.ones(1, 1, dtype=torch.bool),
        )[0]
    # Report the established mean K/V probe, a less symmetric state probe
    # including learned gate factors, and gradients of the full mixed read.
    g = torch.Generator().manual_seed(3470)
    standard = _gradients(state, (k, v), torch.ones_like(state) / state.numel(), True)
    sg = _gradients(state, active, torch.randn(state.shape, generator=g), True)
    mg = _gradients(out, [*active, q], torch.randn(out.shape, generator=g), False)
    assert all(not t[:, p:].count_nonzero() for t in (*sg, *mg[:-1], *standard))
    if path != "native":
        assert not sg[0][:, exact].count_nonzero() and not sg[1][:, exact].count_nonzero()
        if w is not None:
            assert not sg[-1][:, exact].count_nonzero()
    return dict(
        state=state.detach(),
        mass=linear[..., -1].detach(),
        mixed=out.detach(),
        standard=torch.cat([z.flatten() for z in standard]),
        state_grad=dict(zip(("k", "v", *GATES[policy]), sg, strict=True)),
        mixed_grad=torch.cat([z.flatten() for z in mg]),
    )


def _compare(data, truth):
    x, y = data["mass"], truth["mass"]
    assert (y > 0).all()
    return dict(
        state_l2=_relative(data["state"], truth["state"]),
        mass_max_rel=float(((x.double() - y) / y).abs().max()),
        nonpositive_queries=int((x <= 0).sum()),
        nonpositive_features=int((data["state"][..., -1] <= 0).sum()),
        query_min=float(x.min()),
        kv_grad_l2=_relative(data["standard"], truth["standard"]),
        state_grad_l2={
            key: _relative(grad, truth["state_grad"][key])
            for key, grad in data["state_grad"].items()
        },
        mixed_max_abs=float((data["mixed"].double() - truth["mixed"]).abs().max()),
        mixed_grad_l2=_relative(data["mixed_grad"], truth["mixed_grad"]),
    )


def compare(case, policy, seed):
    truth = _run(case, policy, seed, "fp64")
    return {name: _compare(_run(case, policy, seed, name), truth) for name in ("native", "tree")}


def _reduce(rows):
    def reduce(key, values):
        if key == "state_grad_l2":
            return {k: max(r[k] for r in values) for k in values[0]}
        if key.startswith("nonpositive"):
            return sum(values)
        return (min if key == "query_min" else max)(values)

    return {
        name: {key: reduce(key, [row[name][key] for row in rows]) for key in rows[0][name]}
        for name in ("native", "tree")
    }


def audit():
    if torch.get_num_threads() != 1:
        raise ValueError("run on one CPU thread")
    cases = []
    for i, name in enumerate(KINDS):
        policy = "additive" if name == "additive" else "gated"
        case = "initial" if name == "additive" else name
        seeds = [BASE + 257 * i + rank for rank in range(8)]
        cases.append(
            dict(
                case=case,
                policy=policy,
                seeds=seeds,
                **_reduce([compare(case, policy, seed) for seed in seeds]),
            )
        )
    for case in ("adversarial", "remote"):
        for policy in GATES:
            if case == "adversarial" and policy == "gated":
                continue
            seeds = [341]
            cases.append(
                dict(case=case, policy=policy, seeds=seeds, **compare(case, policy, seeds[0]))
            )
    return dict(
        device="cpu",
        torch=str(torch.__version__),
        cases=cases,
        queries_per_seed=160,
        features_per_seed=128,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
