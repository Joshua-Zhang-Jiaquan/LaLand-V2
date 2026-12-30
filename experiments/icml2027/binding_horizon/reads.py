"""Target-blind read interventions at one committed S17 prediction boundary."""

from functools import partial
from types import SimpleNamespace

import torch
from torch.utils._pytree import tree_flatten

import model as block
from architecture import lexical, network
from architecture.archive import Pages
from confirmation_training.binding import bind
from data import check
from evaluation import linked
from read_horizon import scoring, state


_VISIBLE = (4096 - 32) // 16


def _inputs(model, past, seed):
    check(
        torch.is_inference_mode_enabled()
        and torch.is_autocast_enabled("cpu")
        and torch.get_autocast_dtype("cpu") == torch.bfloat16
        and not torch.is_autocast_cache_enabled()
        and torch.get_num_threads() == 1,
        "expected single-thread inference with uncached CPU BF16 autocast",
    )
    c = model.cfg
    check(
        isinstance(model, network.Model)
        and getattr(model.prepare, "__func__", None) is network.Model.prepare
        and getattr(model.commit, "__func__", None) is network.Model.commit
        and not any(m.training for m in model.modules())
        and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
        and c.adjusted
        and c.hierarchy
        and c.max_seq >= 16384
        and c.decoder == "diffusion"
        and c.memory == "additive"
        and c.correction == "surviving"
        and c.retrieval == "lexical"
        and c.archive == "device"
        and c.refinement == "none"
        and c.copy_dim == 64
        and model.copy_head is not None,
        "expected a frozen CPU S17-style model",
    )
    check(
        type(seed) is int
        and isinstance(past, network.Carry)
        and past.history is past.delay is past.latent is past.proposals is None
        and all(
            isinstance(x, Pages) and x.start == 0 for x in (past.keys, past.values, past.copy_ids)
        ),
        "expected a complete additive carry and integer seed",
    )
    b, pages, h, d = state._archive(past.keys, past.values, 0)
    check(
        (b, h, d) == (1, c.kv_heads, c.dh)
        and past.keys.chunks[0].dtype == past.values.chunks[0].dtype == torch.bfloat16
        and _VISIBLE < pages <= (16384 - 32) // 16
        and pages % 2 == 0
        and past.copy_ids.size(1) == pages
        and all(
            x.device.type == "cpu"
            and x.dtype == torch.int32
            and x.ndim == 3
            and x.shape == (1, x.size(1), 16)
            and x.size(1) > 0
            for x in past.copy_ids.chunks
        )
        and torch.is_tensor(past.index)
        and past.index.device.type == "cpu"
        and past.index.dtype == torch.int32
        and past.index.shape == (1, *lexical.INDEX_SHAPE),
        "invalid visible prefix or lexical archive",
    )
    shape = (1, 1, h, 2 * d, d + 1)
    tokens = torch.full((1, 1), pages * 16, dtype=torch.long)
    state._state(past.full, shape, tokens)
    state._state(past.prior, shape, tokens - 16)
    return pages


def _check_read(c, prepared, carry, pages, start, pair):
    _, plan, bank = prepared
    residual, k, v, valid, bg, copy = bank
    ids = torch.tensor([[[pages - 1, *pair]]], dtype=torch.long)
    chosen = ids[:, :, 1:]
    expected = (pages - start - 1 - (chosen >= start).sum(-1)) * 16
    check(
        plan.shape == (1, 1, 32, c.d_model)
        and residual.shape == (1, 1, c.kv_heads, 2 * c.dh, c.dh + 1)
        and residual.dtype == torch.float32
        and k.shape == v.shape == (1, 1, c.kv_heads, 48, c.dh)
        and k.dtype == v.dtype == torch.bfloat16
        and valid.shape == (1, 1, 48)
        and valid.dtype == torch.bool
        and bool(valid.all())
        and bg.dtype == torch.long
        and torch.equal(bg, expected)
        and copy.ids.shape == copy.valid.shape == (1, 1, 32)
        and copy.ids.dtype == torch.long
        and copy.valid.dtype == torch.bool
        and bool(copy.valid.all())
        and copy.keys.shape == (1, 1, 32, 64)
        and all(bool(torch.isfinite(x).all()) for x in (plan, residual, k, v, copy.keys)),
        "invalid prepared read or background count",
    )
    check(
        torch.equal(k, carry.keys.token_read(ids))
        and torch.equal(v, carry.values.token_read(ids))
        and torch.equal(copy.ids, carry.copy_ids.fetch(chosen).long().flatten(2)),
        "read missed the chosen absolute pages",
    )
    # The latest visible page was excluded from prior. A distant exact lane
    # stays valid for the pointer but never enters the recent subtraction.
    included = (chosen >= start).repeat_interleave(16, -1)
    removed = block.state_of(k[:, :, :, 16:], v[:, :, :, 16:], included)
    tolerance = state.ROUND_ATOL + state.ROUND_RTOL * carry.prior[..., -1].abs()
    check(
        torch.equal(residual, carry.prior - removed)
        and bool((residual[..., -1] >= -tolerance).all()),
        "invalid corrected state",
    )
    state._count(residual[..., -1], bg)


def _same(a, b):
    xs, xspec = tree_flatten(a)
    ys, yspec = tree_flatten(b)
    return xspec == yspec and all(
        x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(xs, ys, strict=True)
    )


def _compare(reads):
    for a, b in (("FF", "RF"), ("FR", "RR")):
        left, right = reads[a][0][2], reads[b][0][2]
        check(
            _same((left[1:4], left[5]), (right[1:4], right[5])),
            "state changed the exact read",
        )
    for a, b in (("FF", "FR"), ("RF", "RR")):
        (_, plan, bank), pair = reads[a]
        (_, other, second), alternate = reads[b]
        check(_same(plan, other), "search changed the plan")
        check(pair != alternate or _same(bank, second), "unchanged pair changed the bank")


def prepare(model, past, seed):
    """Return each native (rotation, plan, bank) and its absolute historical pair.

    The last visible page is the query. The still masked 32 positions count
    toward the 4096-position horizon but are absent from both lookup indices.
    """
    pages = _inputs(model, past, seed)
    start = pages - _VISIBLE
    before = scoring._stamp(past)
    visible = past.copy_ids.dense()
    full, short = (
        tuple(scoring._lookup(visible, origin, model.cfg.text_vocab)[0].tolist())
        for origin in (0, start)
    )
    check(
        (full != short) == any(p < start for p in full),
        "recent search changed a fully retained pair",
    )
    recent = state.recent(past, start)
    check(
        all(
            getattr(past, k) is getattr(recent, k)
            for k in past._fields
            if k not in ("full", "prior")
        ),
        "state reconstruction changed the long prefix",
    )
    rebuilt = scoring._stamp((recent.full, recent.prior))
    limited = bind(
        network.Model.prepare,
        memory=SimpleNamespace(partition=partial(state.partition, start=start)),
    )
    # Keep the linked query and rotations native. Only the restricted
    # partition uses a private dependency, with all weights still shared.
    view = SimpleNamespace(
        cfg=model.cfg, bos=model.bos, rotation=model.rotation, prepare=partial(limited, model)
    )
    reads = {}
    for arm in ("FF", "RF", "FR", "RR"):
        restricted = arm[0] == "R"
        reader, carry = (view, recent) if restricted else (model, past)
        if arm[1] == "R":
            prepared, info = linked._read(reader, carry, seed, "recent", list(short))
            pair = short
        else:
            prepared, info = linked._read(reader, carry, seed, "learned")
            pair = full
        check(
            tuple(info["pages"]) == pair and tuple(info["shortlist"][:2]) == full,
            "native route does not agree with the visible prefix",
        )
        if arm == "FF":
            native = info
        else:
            check(
                info["shortlist"] == native["shortlist"]
                and info["regions"] == native["regions"]
                and _same(prepared[0], reads["FF"][0][0]),
                "changed native shortlist or rotation",
            )
        _check_read(model.cfg, prepared, carry, pages, start if restricted else 0, pair)
        reads[arm] = prepared, pair

    check(
        before == scoring._stamp(past) and rebuilt == scoring._stamp((recent.full, recent.prior)),
        "prefix mutated during preparation",
    )
    _compare(reads)
    return reads
