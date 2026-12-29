"""Tiny CPU timing of complete synthetic bank assembly and a first-order adjoint."""

import json
from random import Random
from statistics import median
from time import process_time_ns

import torch

import model
from architecture import archive, memory

from .cost import exact_pages
from .scan import scan


def measure(pages, dim, gated, tile=8, repetitions=5):
    gen = torch.Generator().manual_seed(605)
    rng = Random(44117)
    pos = torch.arange(0, pages, 2)
    chosen = torch.tensor([[exact_pages(p, False, rng)[1:] for p in pos.tolist()]])
    dims = (1, pages, 1, 16, dim)
    k, v = (
        torch.randn(dims, generator=gen).bfloat16().float().requires_grad_() for _ in range(2)
    )
    f = w = None
    if gated:
        f = (0.8 + 0.2 * torch.rand(1, pages, 1, dim * 2, 1, generator=gen)).requires_grad_()
        w = torch.rand(1, pages, 1, dim * 2, 1, generator=gen, requires_grad=True)
    params = (k, v, f, w) if gated else (k, v)
    probe = torch.randn(1, len(pos), 1, dim * 2, dim + 1, generator=gen)

    def step(native):
        start = process_time_ns()
        keys, values = archive.Pages((k,)), archive.Pages((v,))
        per = model.state_of(k, v)
        if native:
            history = memory.scan(per, f, w)
            state, rk, rv, valid, count = memory.partition(
                history, pos, chosen, keys, values, "surviving"
            )
        else:
            state, ids, count = scan(per, pos, chosen, forget=f, write=w, tile=tile)
            rk, rv = keys.token_read(ids), values.token_read(ids)
            valid = model.valid_tokens(ids, 16)
        loss = (probe * state).mean() + rk.square().mean() + rv.square().mean()
        middle = process_time_ns()
        grads = torch.autograd.grad(loss, params)
        end = process_time_ns()
        return (
            ((middle - start) / 1.0e6, (end - middle) / 1.0e6, (end - start) / 1.0e6),
            (state.detach(), rk.detach(), rv.detach(), valid, count),
            grads,
        )

    _, a, ag = step(True)
    _, b, bg = step(False)
    assert all(torch.equal(x, y) for x, y in zip(a[1:], b[1:], strict=True))
    torch.testing.assert_close(a[0], b[0], atol=0.0002, rtol=0.0002)

    def relative(x, y):
        return float((x - y).norm() / y.norm().clamp_min(1.0e-24))

    delta = max(relative(x, y) for x, y in zip(ag, bg, strict=True))
    assert delta < 0.0002
    del a, b, ag, bg
    samples = {"native": [], "tree": []}
    for i in range(repetitions):
        for native in (True, False) if i % 2 == 0 else (False, True):
            times, _, _ = step(native)
            samples["native" if native else "tree"].append(times)
    totals = {
        name: dict(
            zip(
                ("forward", "backward", "total"),
                [median(ms) for ms in zip(*values, strict=True)],
                strict=True,
            )
        )
        for name, values in samples.items()
    }
    return dict(
        pages=pages,
        dim=dim,
        policy="gated" if gated else "additive",
        tile=tile,
        max_grad_relative_l2=delta,
        median_process_ms=totals,
        total_ratio=totals["tree"]["total"] / totals["native"]["total"],
    )


def benchmark():
    if torch.get_num_threads() != 1:
        raise ValueError("use a single CPU thread")
    return dict(
        device="cpu",
        torch=str(torch.__version__),
        warmup=1,
        repetitions=5,
        rows=[measure(p, d, g) for p, d in ((32, 8), (128, 8), (64, 64)) for g in (False, True)],
    )


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, sort_keys=True, allow_nan=False))
