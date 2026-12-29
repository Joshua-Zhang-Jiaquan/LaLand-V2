"""Small streamed CPU comparison and a separate narrow synthetic depth check."""

import json
from random import Random
from statistics import median
from time import process_time_ns
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from architecture import archive, memory
import model
from numerics.exclusion import feature
from positive_scan.cost import exact_pages

from .prefix import Prefix
from .accounting import inventory


def relative(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-24))


def sample(pages, dim, gated, seed=113):
    gen = torch.Generator().manual_seed(seed)
    shape = (1, pages, 1, 16, dim)
    data = [torch.randn(shape, generator=gen).bfloat16().float() for _ in range(2)]
    if gated:
        f = 0.8 + 0.2 * torch.rand((1, pages, 1, dim * 2, 1), generator=gen)
        w = torch.rand(f.shape, generator=gen)
        data.extend((f, w))
    return [x.requires_grad_() for x in data]


def traces(pages, cut):
    if not (pages > 0 and cut > 0 and pages % cut == 0 and cut % 2 == 0):
        raise ValueError("expected aligned positive even cuts")
    random = Random(44117)
    for start in range(0, pages, cut):
        stop = start + cut
        pos = torch.arange(start, stop, 2)
        picked = torch.tensor([[exact_pages(p, False, random)[1:] for p in pos.tolist()]])
        yield start, stop, pos, picked


def readout(data, cuts, chunk, *, native):
    """Run the two unmodified native primitives or the new append over matched cuts."""
    keys = values = past = None
    tree = None if native else Prefix(chunk=chunk)
    results = []
    for start, stop, pos, chosen in cuts:
        k, v, *gates = [x[:, start:stop] for x in data]
        f, w = gates or (None, None)
        if native:
            keys = archive.Pages.append(keys, k)
            values = archive.Pages.append(values, v)
            scan = memory.scan(model.state_of(k, v), f, w, past=past)
            row = memory.partition(scan, pos, chosen, keys, values, "surviving")
            # Mirror network.Model's carry. scan.full is a per-query output,
            # whereas the input field past.full is the preceding cut's final state.
            past = SimpleNamespace(
                full=scan.final, prior=scan.prior, history=scan.history, delay=scan.delay
            )
        else:
            tree = tree.append(k, v, forget=f, write=w)
            row = tree.partition(pos, chosen)[:5]
        results.append(row)
    return tuple(torch.cat(group, 1) for group in zip(*results, strict=True))


def measure(pages, cut, dim, chunk, gated, repeats):
    data = sample(pages, dim, gated)
    cuts = list(traces(pages, cut))
    probe = torch.randn(
        (1, pages // 2, 1, 2 * dim, dim + 1), generator=torch.Generator().manual_seed(623)
    )

    def step(native):
        t0 = process_time_ns()
        out = readout(data, cuts, chunk, native=native)
        value = (probe * out[0]).mean() + out[1].square().mean() + out[2].square().mean()
        t1 = process_time_ns()
        gradients = torch.autograd.grad(value, data)
        t2 = process_time_ns()
        return (
            ((t1 - t0) / 1e6, (t2 - t1) / 1e6, (t2 - t0) / 1e6),
            tuple(t.detach() for t in out),
            gradients,
        )

    _, a, da = step(True)
    _, b, db = step(False)
    assert all(torch.equal(x, y) for x, y in zip(a[1:], b[1:], strict=True))
    e1 = relative(a[0], b[0])
    e2 = max(relative(x, y) for x, y in zip(da, db, strict=True))
    assert e1 < 0.0002 and e2 < 0.0002
    records = {True: [], False: []}
    for i in range(repeats):
        for name in (True, False) if i % 2 == 0 else (False, True):
            timings, _, _ = step(name)
            records[name].append(timings)

    def summarize(rows):
        return dict(
            zip(("forward", "backward", "total"), map(median, zip(*rows, strict=True)), strict=True)
        )

    base, online = summarize(records[True]), summarize(records[False])
    return dict(
        pages=pages,
        cut=cut,
        dim=dim,
        chunk=chunk,
        gated=gated,
        state_l2=e1,
        gradient_max_l2=e2,
        native=base,
        online=online,
        total_ratio=online["total"] / base["total"],
    )


def narrow():
    """One four-wide head and 4,096 pages. Compare to FP64 positive prefix products."""
    p, d = 4096, 4
    exact = [p - 1, p - 31, p - 1441]
    gen = torch.Generator().manual_seed(331)
    k, v, f, w = sample(p, d, True)
    with torch.no_grad():
        f.mul_(0.004).add_(0.996)
        w.fill_(0.0001)
        w[:, exact] = 0.999
    tree = Prefix(chunk=16)
    appends = 0
    for start in range(0, p, 119):
        stop = min(p, start + 119)
        tree = tree.append(
            k[:, start:stop], v[:, start:stop], forget=f[:, start:stop], write=w[:, start:stop]
        )
        appends += 1
    bank = tree.partition(torch.tensor([p]), torch.tensor([[exact[1:]]]))
    assert int(bank.tokens) == 16 * (p - 3) and bank.ids.flatten().tolist() == exact
    probe = torch.randn(bank.state.shape, generator=gen)
    args = [k, v, f, w]
    grads = torch.autograd.grad((bank.state * probe).sum(), args)
    keys, values, forget, write = [t.detach().double().requires_grad_() for t in args]
    pages = feature(keys).transpose(-1, -2) @ F.pad(values, (0, 1), value=1.0)
    survive = forget[:, 1:].flip(1).cumprod(1).flip(1)
    survive = torch.cat((survive, torch.ones_like(forget[:, :1])), 1)
    keep = torch.ones(1, p, 1, 1, 1, dtype=torch.float64)
    keep[:, exact] = 0.0
    reference = (pages * write * keep * survive).sum(1, keepdim=True)
    truth = torch.autograd.grad((reference * probe).sum(), (keys, values, forget, write))
    for i, grad in enumerate(grads):
        if i == 2:
            assert (grad[:, exact] != 0).all()
        else:
            assert not grad[:, exact].count_nonzero()
    assert (reference[..., -1] > 0).all() and (bank.state[..., -1] > 0).all()
    return dict(
        pages=p,
        dim=d,
        heads=1,
        chunk=tree.chunk,
        appends=appends,
        ages=[p - i for i in exact],
        state_l2=relative(bank.state, reference),
        mass_max_rel=float(
            ((bank.state.detach()[..., -1] / reference.detach()[..., -1]) - 1).abs().max()
        ),
        gradients_l2={
            name: relative(x, y)
            for name, x, y in zip(("k", "v", "forget", "write"), grads, truth, strict=True)
        },
        inventory=inventory(tree),
        work=bank.work,
    )


def timing():
    if torch.get_num_threads() != 1:
        raise ValueError("one CPU thread required")
    rows = [
        measure(64, cut, dim, 16, gated, 5)
        for dim in (8, 64)
        for cut in (8, 64)
        for gated in (False, True)
    ]
    return dict(
        device="cpu",
        clock="process_time_ns",
        units="ms",
        repeats=5,
        warmups=1,
        torch=str(torch.__version__),
        rows=rows,
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("narrow", "timing"))
    mode = cli.parse_args().action
    if torch.get_num_threads() != 1:
        raise ValueError("one CPU thread required")
    print(
        json.dumps(
            narrow() if mode == "narrow" else timing(), indent=2, sort_keys=True, allow_nan=False
        )
    )
