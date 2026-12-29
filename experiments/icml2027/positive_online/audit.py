"""CPU accuracy and first gradients on the same 47 generated exclusion fixtures."""

import json
import math
import torch

import model
from positive_scan import audit as prior
from .prefix import Prefix

CHUNK = 16


def online(case, policy, seed):
    p, chosen, key, value, query, f, w, lk, lv = prior._sample(case, seed)
    k, v, q = (t.float().requires_grad_() for t in (key, value, query))
    f = f.requires_grad_() if "forget" in prior.GATES[policy] else None
    w = w.requires_grad_() if "write" in prior.GATES[policy] else None
    active = [t for t in (k, v, f, w) if t is not None]
    boundaries = sorted({i for i in (1, 3, 7, 16, 22, 29, 39, 60, p, p + 2) if i <= p + 2})
    at = torch.tensor([p])
    selected = torch.tensor([[chosen]])
    tree = Prefix(chunk=CHUNK)
    start = 0
    for stop in boundaries:
        tree = tree.append(
            k[:, start:stop],
            v[:, start:stop],
            forget=f[:, start:stop] if f is not None else None,
            write=w[:, start:stop] if w is not None else None,
        )
        start = stop
        if stop == p:
            with torch.no_grad():
                earlier = tree.partition(at, selected)
    bank = tree.partition(at, selected)
    state = bank.state
    exact = [p - 1, *chosen]
    assert torch.equal(state, earlier.state)
    assert bank.ids[0, 0].tolist() == exact
    assert bank.valid.all() and int(bank.tokens) == (p - 3) * 16
    for raw, pages in ((k, bank.keys), (v, bank.values)):
        assert torch.equal(pages, raw[:, exact].transpose(1, 2).flatten(2, 3)[:, None])
    exact_k = torch.cat((bank.keys, lk.float()), 3)
    exact_v = torch.cat((bank.values, lv.float()), 3)
    exponent = 0.5 + math.log(min(1, 80 / ((p - 3) * 16)))
    linear = model.phi(q.view(1, 1, 1, -1, 64)) @ state
    out = model.read_partition(
        q,
        state,
        exact_k,
        exact_v,
        torch.ones(1, 1, 80, dtype=torch.bool),
        torch.full_like(q[..., :1], exponent),
        bank.tokens > 0,
    )[0]
    generator = torch.Generator().manual_seed(3470)
    standard = prior._gradients(state, (k, v), torch.ones_like(state) / state.numel(), True)
    sg = prior._gradients(state, active, torch.randn(state.shape, generator=generator), True)
    mg = prior._gradients(out, [*active, q], torch.randn(out.shape, generator=generator), False)
    assert not any(t[:, p:].count_nonzero() for t in (*sg, *mg[:-1], *standard))
    assert not sg[0][:, exact].count_nonzero() and not sg[1][:, exact].count_nonzero()
    if w is not None:
        assert not sg[-1][:, exact].count_nonzero()
    return dict(
        state=state.detach(),
        mass=linear[..., -1].detach(),
        mixed=out.detach(),
        standard=torch.cat([z.flatten() for z in standard]),
        state_grad=dict(zip(("k", "v", *prior.GATES[policy]), sg, strict=True)),
        mixed_grad=torch.cat([z.flatten() for z in mg]),
    )


def compare(case, policy, seed):
    truth = prior._run(case, policy, seed, "fp64")
    candidate = online(case, policy, seed)
    original = prior._run(case, policy, seed, "native")
    return dict(native=prior._compare(original, truth), online=prior._compare(candidate, truth))


def summary(case, policy, seeds):
    data = [compare(case, policy, s) for s in seeds]
    # Share the exact max/min/total definitions of the original paired stress test.
    values = prior._reduce([dict(native=d["native"], tree=d["online"]) for d in data])
    return dict(
        case=case, policy=policy, seeds=seeds, native=values["native"], online=values["tree"]
    )


def audit():
    if torch.get_num_threads() != 1:
        raise ValueError("one CPU thread required")
    cases = []
    for i, name in enumerate(prior.KINDS):
        policy = "additive" if name == "additive" else "gated"
        case = "initial" if name == "additive" else name
        seeds = [prior.BASE + 257 * i + rank for rank in range(8)]
        cases.append(summary(case, policy, seeds))
    for case in ("adversarial", "remote"):
        for policy in prior.GATES:
            if case == "adversarial" and policy == "gated":
                continue
            cases.append(summary(case, policy, [341]))
    return dict(
        device="cpu",
        torch=str(torch.__version__),
        cases=cases,
        queries_per_seed=160,
        features_per_seed=128,
        chunk=CHUNK,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
