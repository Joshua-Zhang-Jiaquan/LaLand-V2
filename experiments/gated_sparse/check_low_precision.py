"""Deterministic, synthetic forward and backward comparisons. No checkpoint required."""

import json
import torch
import reference as ref
import low_precision as lp


def case(n, d, seed, rate):
    gen = torch.Generator().manual_seed(seed)

    def sample(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    ids = torch.arange(max(0, n - 48), n)
    if n >= 128:
        ids = torch.cat(
            (
                torch.arange(16),
                torch.arange(n // 2, n // 2 + 16),
                torch.arange(n - 16, n),
            )
        )
    return (
        sample(n, d),
        sample(n, d),
        -rate * sample(n, 2 * d).abs(),
        sample(n).sigmoid(),
        ids,
        sample(8, d),
        sample(32, d),
        sample(32, d),
        sample(8) * 0.25,
    )


def packed(args, levels=True, reductions=True):
    k, v, ld, w, ids, q, ak, av, l = args
    plan = lp.prepare_packed(
        lp.pack(k),
        lp.pack(v),
        lp.pack_decay(ld),
        lp.pack(w[:, None]),
        ids,
        round_levels=levels,
    )
    out = lp.read(
        plan,
        lp.pack(q),
        lp.pack(ak),
        lp.pack(av),
        lp.pack(l[:, None]),
        round_reductions=reductions,
    )
    return plan, out


def oracle(args):
    k, v, ld, w, ids, q, ak, av, l = args
    return ref.read(ref.prepare(k, v, ld, w, ids, exclude_on_write=True), q, ak, av, l)


def rel(x, y):
    return (
        (x.double() - y.double()).norm() / y.double().norm().clamp_min(1.0e-20)
    ).item()


def gradient(args, model, checkpoints=False):
    from contextlib import nullcontext

    data = [x.clone().requires_grad_(x.is_floating_point()) for x in args]
    with lp.byte_checkpoints() if checkpoints else nullcontext():
        out = model(data)
        loss = out.square().sum()
    grads = torch.autograd.grad(loss, [a for a in data if a.requires_grad])
    assert all(torch.isfinite(x).all() and x.dtype == out.dtype for x in grads)
    return torch.cat([x.flatten() for x in grads]).double()


def report():
    runs = []
    for n in [64, 257, 1024, 4096]:
        for decay in [0.0, 0.001, 0.1]:
            for seed in [42, 43, 44]:
                data = case(n, 32, seed, decay)
                widened = [x.double() if x.is_floating_point() else x for x in data]
                gold = oracle(widened)
                plan, b = packed(data, reductions=False)
                _, control = packed(data, False, False)
                _, _, _, _, _, q, ak, av, c = data
                strict = lp.read(
                    plan,
                    lp.pack(q),
                    lp.pack(ak),
                    lp.pack(av),
                    lp.pack(c[:, None]),
                    round_reductions=True,
                )
                shared = lp.read(
                    plan,
                    lp.pack(q),
                    lp.pack(ak),
                    lp.pack(av),
                    lp.pack(c[:, None]),
                    round_reductions=True,
                    split_probabilities=False,
                )
                assert strict.unpack().isfinite().all()
                bf16_bytes = 2 * (2 * 32 * 33 + 2 * 48 * 32)
                run = dict(
                    n=n,
                    rate=decay,
                    seed=seed,
                    plan_bytes=plan.nbytes(),
                    bf16_bytes=bf16_bytes,
                    shared_scale8_rel_l2=rel(shared.unpack(), gold),
                    reductions8_rel_l2=rel(strict.unpack(), gold),
                    levels8_rel_l2=rel(b.unpack(), gold),
                    levels16_rel_l2=rel(control.unpack(), gold),
                )
                if n == 257:
                    target = gradient(widened, oracle)
                    hybrid = gradient(
                        data,
                        lambda a: lp.training_read(*a, round_reductions=False),
                        True,
                    )
                    run["bf16_reduction_gradient_rel_l2"] = rel(hybrid, target)
                    for tags, check in [("saved8", True), ("saved16", False)]:
                        g = gradient(data, lambda a: lp.training_read(*a), check)
                        run[tags + "_gradient_rel_l2"] = rel(g, target)
                        run[tags + "_gradient_cosine"] = (
                            torch.nn.functional.cosine_similarity(
                                g, target, dim=0
                            ).item()
                        )
                runs.append(run)
    scores = torch.randn(
        4096, 16, generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16
    )
    valid = torch.ones_like(scores, dtype=torch.bool)
    low_pair, _ = lp.route(lp.pack(scores), valid)
    pairs, base = ref.pair_policy(scores, valid)
    bf_pair = pairs[base.argmax(1)]
    changed = (low_pair != bf_pair).any(1)
    # The candidate ordering is unchanged. Only quantizing scores can affect the pair.
    return dict(
        torch_version=str(torch.__version__).split("+")[0],
        cases=runs,
        routing=dict(
            rows=len(scores), changed_pairs=int(changed.sum()), seed=42, candidates=16
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), allow_nan=False, indent=2))
