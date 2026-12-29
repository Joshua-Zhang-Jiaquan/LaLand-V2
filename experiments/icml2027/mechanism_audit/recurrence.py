"""Compare the deployed scan with a separate dense FP64 equation and Jacobian products."""

import math
from types import SimpleNamespace

import torch
from torch.nn import functional as F
import model
from architecture import memory
from architecture.archive import Pages

POLICIES = ("additive", "forget", "write", "gated")


def error(observed, expected):
    diff = (observed.double() - expected.double()).flatten()
    return dict(
        max_abs=float(diff.abs().max()),
        rel_l2=float(diff.norm() / expected.double().norm().clamp_min(1e-30)),
    )


def gates(policy, h, u):
    f = 0.8 + 0.2 * torch.sigmoid(h) if policy in ("forget", "gated") else None
    w = 0.0001 + 0.9999 * torch.sigmoid(u) if policy in ("write", "gated") else None
    return f, w


def explicit(k, v, f, w, chosen):
    # phi, all linear writes and each exclusion are constructed without
    # calling any release feature, scan, archive or subtraction function.
    d = k.size(-1)
    phi = torch.cat((k.softmax(-1), (-k).softmax(-1)), -1) * math.sqrt(d / 2.0)
    writes = phi.transpose(-1, -2) @ torch.cat((v, torch.ones_like(v[..., :1])), -1)
    if w is not None:
        writes = w * writes
    full = []
    corrected = []
    for s, (left, right) in enumerate(chosen[0].tolist()):
        p = 2 * s
        terms = writes[:, :p]
        if f is not None and p:
            tail = torch.cat((f[:, 1:p], torch.ones_like(f[:, :1])), 1)
            terms = terms * tail.flip(1).cumprod(1).flip(1)
        keep = [i for i in range(p) if i not in (p - 1, left, right)]
        full.append(terms.sum(1))
        corrected.append(terms[:, keep].sum(1))
    return torch.stack(full, 1), torch.stack(corrected, 1)


def live(k, v, f, w, chosen, cuts):
    pk = pv = carry = None
    start = 0
    full = []
    corrected = []
    for width in cuts:
        stop = start + width
        sl = slice(start, stop)
        pk, pv = Pages.append(pk, k[:, sl]), Pages.append(pv, v[:, sl])
        scan = memory.scan(
            model.state_of(k[:, sl], v[:, sl]),
            None if f is None else f[:, sl],
            None if w is None else w[:, sl],
            carry,
        )
        q = chosen[:, start // 2 : stop // 2]
        pos = torch.arange(start, stop, 2)
        state, rk, rv, valid, count = memory.partition(scan, pos, q, pk, pv, "surviving")
        assert torch.equal(count, ((pos - 1).clamp_min(0)[None] - (q >= 0).sum(-1)) * 16)
        for j, p in enumerate(pos.tolist()):
            active = [i for i in (p - 1, *q[0, j].tolist()) if i >= 0]
            assert int(valid[0, j].sum()) == 16 * len(active)
            for row, archive in ((rk, k), (rv, v)):
                want = archive[:, active].transpose(1, 2).flatten(2, 3)
                assert torch.equal(row[:, j, :, : 16 * len(active)], want)
        full.append(scan.full)
        corrected.append(state)
        carry = SimpleNamespace(
            full=scan.final, prior=scan.prior, history=scan.history, delay=scan.delay
        )
        start = stop
    return torch.cat(full, 1), torch.cat(corrected, 1)


def compare(policy, seed=8293, cuts=(4, 68, 6)):
    assert policy in POLICIES and all(n % 2 == 0 and n for n in cuts)
    gen = torch.Generator().manual_seed(seed)
    n = sum(cuts)

    def r(*shape):
        return torch.randn(*shape, generator=gen)

    source = (r(1, n, 2, 16, 4), r(1, n, 2, 16, 4), r(1, n, 2, 8, 1) + 1, r(1, n, 2, 8, 1))
    selection = torch.tensor(
        [
            [
                (-1, -1) if p == 0 else (0, -1) if p == 2 else (0, p - 2) if p % 4 else (1, p - 2)
                for p in range(0, n, 2)
            ]
        ]
    )
    probe = r(1, n // 2, 2, 8, 5)
    second = r(*probe.shape)

    def run(dtype, reference):
        raw = [t.to(dtype).requires_grad_(True) for t in source]
        f, w = gates(policy, *raw[2:])
        args = (*raw[:2], f, w, selection)
        full, bg = explicit(*args) if reference else live(*args, cuts)
        score = (full * probe).sum() + (bg * second).sum()
        grad = torch.autograd.grad(score, raw, allow_unused=True)
        return dict(
            full=full.detach(),
            corrected=bg.detach(),
            **{
                name: g
                for name, g in zip(("keys", "values", "forget", "write"), grad, strict=True)
                if g is not None
            },
        )

    expected = run(torch.float64, True)
    actual = run(torch.float32, False)
    assert expected.keys() == actual.keys()
    return {k: error(actual[k], expected[k]) for k in actual}
