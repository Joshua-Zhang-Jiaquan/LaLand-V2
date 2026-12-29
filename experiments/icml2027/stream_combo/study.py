"""Recompute two immutable CPU trajectories, with and without row-scoped optimizations."""

import gc
from io import BytesIO

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

import architecture
from data import check
from long_training.contract import digest
from route_replay import ddp as ref
from stream_update.state import state
from training import train
from .runtime import CELLS, closed, dispatch, pad


def setup(decoder):
    check(decoder in ("diffusion", "ar"), "wrong decoder")
    cfg = architecture.preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        hierarchy=decoder == "diffusion",
        decoder=decoder,
        ce_chunk=13,
    )
    spec = ref.recipe("lexical" if cfg.hierarchy else "ar", cfg)
    check(spec.policy is None and spec.stream == {"256": [64, 2]}, "expected nested replay")
    return cfg, spec, ref.fixture.Generated(width=ref.WIDTH, vocabulary=cfg.text_vocab)


def create(cell, cfg):
    torch.manual_seed(ref.SEED + ref.dist.get_rank())
    model = CELLS[cell](cfg)
    net = DDP(
        model.train(), gradient_as_bucket_view=True, bucket_cap_mb=64, broadcast_buffers=False
    )
    opt = train.optimizer(model, False)
    return net, opt


def snapshot(net, opt):
    closed(net.module)
    buff = BytesIO()
    package = dict(
        model=net.module.state_dict(),
        optimizer=opt.state_dict(),
        step=1,
        rank=ref.dist.get_rank(),
        rng=torch.get_rng_state(),
    )
    torch.save(package, buff)
    return buff.getvalue()


def recover(cell, cfg, payload, expected):
    net, opt = create(cell, cfg)
    d = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    check(d["step"] == 1 and d["rank"] == ref.dist.get_rank(), "snapshot identity")
    net.module.load_state_dict(d["model"], strict=True)
    opt.load_state_dict(d["optimizer"])
    opt.zero_grad(set_to_none=True)
    closed(net.module)
    check(state(net.module, opt, 1, False) == dict(expected, gradients=None), "optimizer restore")
    torch.set_rng_state(d["rng"])
    check(torch.equal(torch.get_rng_state(), d["rng"]), "random state restore")
    return net, opt


def sums(rows):
    if not rows:
        return {}
    return {k: sum(x[k] for x in rows) for k in rows[0]}


def observe(net, opt, data, settings, num, expected):
    before = getattr(net.module, "witness", {}).get("backward", 0)
    inputs, grads, edge, plans, casts = dispatch(net, opt, data, settings, num)
    train.consensus(edge)
    ranks = train.gather((inputs, grads))
    check(
        [a == b for a, b in zip(ranks[0][1], ranks[1][1], strict=True)]
        == [False, False, False, True],
        "accumulation or synchronization changed",
    )
    path = digest(ranks)
    check(
        dict(**edge, input_and_accumulation_sha256=path, route_totals=expected["route_totals"])
        == expected,
        "mismatch against the prior native trajectory",
    )
    counts = train.gather((plans, casts))
    pages = sums([r for p, _ in counts for r in p])
    head = sums([r for _, c in counts for r in c])
    if plans:
        check(pages == dict(expected["route_totals"], backward=ref.BATCH), "wrong plan counts")
    if casts:
        check(head["casts"] == head["backward"] == ref.BATCH, "wrong cast count")
    after = getattr(net.module, "witness", {}).get("backward", 0)
    witness = sum(train.gather(after - before))
    check(
        witness == (head["forward"] if isinstance(net.module, pad.Research) else 0),
        "padded edge count",
    )
    return dict(
        reference=digest(expected),
        counts=digest(counts),
        routes=pages,
        vocabulary=head,
        padded_derivatives=witness,
    )


def trajectory(cell, expected, native=None):
    cfg, settings, data = setup(expected["decoder"])
    net, opt = create(cell, cfg)
    initial = train.consensus(state(net.module, opt, 0, False))
    check(initial["model"] == expected["initial"], "different initial model")
    first, second = expected["updates"]
    a = observe(net, opt, data, settings, 1, first)
    saved = snapshot(net, opt)
    previous = state(net.module, opt, 1, True)
    b = observe(net, opt, data, settings, 2, second)
    del net, opt
    gc.collect()
    restored = []
    for source, payload in (("self", saved), ("native", native)):
        if payload is None:
            check(source == "native" and cell == "native", "native checkpoint required")
            continue
        net, opt = recover(cell, cfg, payload, previous)
        check(observe(net, opt, data, settings, 2, second) == b, "different update after restore")
        restored.append(source)
        del net, opt
        gc.collect()
    return dict(cell=cell, updates=[a, b], restored=restored), saved


def matrix(expected):
    results = []
    native = None
    for cell in CELLS:
        row, payload = trajectory(cell, expected, native)
        if cell == "native":
            native = payload
        del payload
        results.append(row)
        if ref.dist.get_rank() == 0:
            print("verified", expected["decoder"], cell, flush=True)
    return dict(decoder=expected["decoder"], hierarchy=expected["hierarchy"], arms=results)
