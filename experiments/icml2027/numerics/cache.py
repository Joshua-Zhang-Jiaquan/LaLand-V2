"""Count live K/V storage before backward using tiny synthetic CPU tensors only."""

import gc
import json
import weakref

import controls
import torch


def retained(family="dense", group=4, segments=16):
    torch.manual_seed(33)
    n = 64 * segments
    if segments not in (4, 8, 16, 32) or group not in (1, 2, 4, 8, 16):
        raise ValueError("bounded CPU fixtures only")
    model = controls.build_model(controls.preset("tiny", family=family, layers=1))
    x = torch.randint(0, 96, (1, n))
    noise = controls.corruption(x, torch.zeros_like(x, dtype=torch.bool), 88)
    observed = []
    original = model._segment

    def capture(*args):
        z, state = original(*args)
        for layer in state.layers:
            for item in (layer.keys, layer.values):
                if item is not None:
                    for t in item.chunks if hasattr(item, "chunks") else (item,):
                        observed.append((state.length, weakref.ref(t)))
        return z, state

    model._segment = capture
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        out = model(x, *noise, segment=64, group=group)
    gc.collect()
    storage = {}
    surviving = set()
    for length, weak in observed:
        t = weak()
        if t is not None:
            surviving.add(length)
            storage[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
    full = 2 * n * model.cfg.kv_heads * model.cfg.dh * 2
    out[0].sum().backward()
    if any(
        p.grad is None or not torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    ):
        raise RuntimeError("missing gradient")
    return dict(
        family=family,
        group=group,
        segments=segments,
        segment_length=64,
        live_prefix_endpoints=sorted(surviving),
        unique_storage_bytes=sum(storage.values()),
        one_final_cache_bytes=full,
        storage_multiple=sum(storage.values()) / full,
    )


def dense_projection(size, n):
    """Analytic lower bound for the original concatenating implementation only."""
    cfg = controls.preset(size, family="dense")
    pieces = n // 4096
    full = 2 * 2 * cfg.layers * cfg.kv_heads * cfg.dh * n
    return dict(
        size=size,
        positions=n,
        pieces=pieces,
        final_kv_gib=full / 2**30,
        concatenated_prefix_kv_gib=full * (pieces - 1) / 2 / 2**30,
    )


def audit():
    torch.set_num_threads(1)
    cases = [
        ("dense", 1),
        ("dense", 4),
        ("dense", 16),
        ("window", 4),
        ("linear", 4),
        ("sparse", 4),
        ("hybrid", 4),
    ]
    return dict(
        torch_version=str(torch.__version__),
        device="cpu",
        trace=[retained(family, group) for family, group in cases],
        old_dense_projection=[
            dense_projection(size, n)
            for size in ("200m", "1b")
            for n in (65536, 131072, 262144, 524288)
        ],
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
