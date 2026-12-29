"""Count live synthetic carry storage and compare a flattened-checkpoint replay."""

import argparse
import gc
import json
import weakref
from collections import Counter
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

import architecture
from architecture import network


def _nested(fn, *args):
    """The prior implementation, used only by the comparison harness."""
    return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)


def measure(segments=16, group=4, flat=False, copy=True, latent=False):
    torch.manual_seed(33)
    n = 64 * segments
    if not 4 <= segments <= 128 or not 1 <= group <= 16:
        raise ValueError("use bounded synthetic fixtures")
    c = architecture.preset(
        "tiny",
        memory="gated",
        retrieval="indexed",
        refinement="diffusion" if latent else "deterministic",
        location="persistent",
        rounds=2,
        copy_dim=64 if copy else 0,
        encoder_layers=1,
        denoiser_layers=1,
    )
    m = architecture.build_model(c)
    ids = torch.randint(0, c.text_vocab, (1, n))
    noise = architecture.corruption(ids, ids.eq(-1), 88)
    teacher = torch.randn(1, n, c.d_model) if latent else None
    original = m._segment
    refs = []
    prepare = m.prepare

    def inspect_bank(blocks, rot, *args, **kwargs):
        result = prepare(blocks, rot, *args, **kwargs)
        for name, tensors in (("rotation", rot), ("bank", result[1][:5])):
            for t in tensors:
                refs.append((name, weakref.ref(t)))
        return result

    m.prepare = inspect_bank

    def capture(*args):
        out, state = original(*args)
        for name, parts in (
            ("kv", (*state.keys.chunks, *state.values.chunks)),
            ("route", state.route.chunks),
            ("factors", state.history[1].chunks),
            ("copy_ids", state.copy_ids.chunks if state.copy_ids else ()),
            ("index", (state.index,)),
            (
                "recurrent",
                (
                    *state.encoder,
                    state.last,
                    state.prior,
                    state.full,
                    state.latent,
                    state.history[0],
                ),
            ),
        ):
            for x in parts:
                refs.append((name, weakref.ref(x)))
        return out, state

    m._segment = capture
    with patch.object(network, "stream_checkpoint", network.stream_checkpoint if flat else _nested):
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            result = m(ids, *noise, segment=64, group=group, teacher=teacher)
            loss = result[0].mean() / n + 0.05 * result[1].mean() + 0.01 * result[3].mean()
        gc.collect()
        physical = Counter()
        logical = Counter()
        seen = set()
        for name, ref in refs:
            t = ref()
            if t is not None and t.untyped_storage().data_ptr() not in seen:
                seen.add(t.untyped_storage().data_ptr())
                physical[name] += t.untyped_storage().nbytes()
                logical[name] += t.numel() * t.element_size()
        del t
        loss.backward()
    grads = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.requires_grad}
    assert all(g.isfinite().all() for g in grads.values())
    full = 2 * n * c.kv_heads * c.dh * 2
    return {
        "segments": segments,
        "group": group,
        "flat": flat,
        "latent": latent,
        "kv_payload": full,
        "logical_ratio": logical["kv"] / full,
        "storage_ratio": physical["kv"] / full,
        "unique_storage": {k: v for k, v in physical.items() if k not in ("rotation", "bank")},
        "total": sum(v for k, v in physical.items() if k not in ("rotation", "bank")),
        "rotary_bytes": physical["rotation"],
        "decoder_bank_bytes": physical["bank"],
        "objective": float(loss.detach()),
    }, grads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", type=int, default=16)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--latent", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    nested, a = measure(**vars(args))
    flat, b = measure(**vars(args), flat=True)
    assert nested["objective"] == flat["objective"] and a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    print(json.dumps({"nested": nested, "flat": flat, "exact_gradients": len(a)}, indent=2))


if __name__ == "__main__":
    main()
