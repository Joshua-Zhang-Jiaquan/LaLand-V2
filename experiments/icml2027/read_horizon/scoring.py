"""Factor the state and lexical read spans while keeping the long S17 encoding."""

import math
from functools import partial
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_flatten

import model as block
from architecture import lexical, network
from architecture.archive import Pages
from confirmation_training.binding import bind
from data import check
from evaluation.development import slot_logits

from . import state


# Absolute pages. The first read sees 240 recent pages, the last sees 254.
_START = 768
_CUTS = range(1008, 1024, 2)


def _inputs(model, docs):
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
        and model.prepare.__func__ is network.Model.prepare
        and model.commit.__func__ is network.Model.commit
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
        isinstance(docs, np.ndarray)
        and docs.shape == (2, 16384)
        and docs.dtype.kind in "iu"
        and 0 <= docs.min()
        and docs.max() < c.text_vocab,
        "expected two clean 16K rows",
    )
    return torch.tensor(docs.astype("int64"))


def _lookup(visible, start, vocab):
    """Rebuild a relative index from just the observable pages, then translate once."""
    pages = visible[:, start:].to(torch.int32)
    b, n, _ = pages.shape
    ids = Pages((pages,))
    _, prior = lexical.lookup(
        pages, torch.arange(0, n, 2), 0, None, ids, b, skip=True, text_vocab=vocab
    )
    ranked, _ = lexical.lookup(None, torch.tensor([n]), n, prior, ids, b, text_vocab=vocab)
    pair = ranked[:, 0, :2]
    check(
        bool(((pair >= 0) & (pair < n - 1)).all()) and bool((pair[:, 0] != pair[:, 1]).all()),
        "invalid historical pair",
    )
    return pair + start


def _stamp(carry):
    # Inference tensors have no version counter. Hash without retaining a second archive.
    h = sha256()
    for x in tree_flatten(carry)[0]:
        if torch.is_tensor(x) and x.numel():
            h.update(x.contiguous().view(-1).view(torch.uint8).numpy())
    return h.digest()


def _check_read(c, plan, bank, pair, start, carry):
    residual, k, v, valid, bg, copy = bank
    pos = torch.tensor(list(_CUTS))
    expected = 16 * (pos - start - 1 - (pair >= start).sum(-1))
    reads = torch.cat(((pos - 1)[None, :, None].expand(2, -1, -1), pair), -1)
    check(
        plan.shape == (2, 8, 32, c.d_model)
        and residual.shape == (2, 8, c.kv_heads, 2 * c.dh, c.dh + 1)
        and residual.dtype == torch.float32
        and k.shape == v.shape == (2, 8, c.kv_heads, 48, c.dh)
        and k.dtype == v.dtype == torch.bfloat16
        and valid.shape == (2, 8, 48)
        and valid.dtype == torch.bool
        and bool(valid.all())
        and bg.dtype == torch.long
        and torch.equal(bg, expected)
        and copy.ids.shape == copy.valid.shape == (2, 8, 32)
        and copy.ids.dtype == torch.long
        and copy.valid.dtype == torch.bool
        and bool(copy.valid.all())
        and copy.keys.shape == (2, 8, 32, 64)
        and all(bool(torch.isfinite(x).all()) for x in (plan, residual, k, v, copy.keys)),
        "invalid prepared read or background count",
    )
    # Check both partition implementations at the same subtraction tolerance.
    included = (pair >= start).repeat_interleave(16, dim=-1)
    removed = block.state_of(k[:, :, :, 16:], v[:, :, :, 16:], included)[..., -1]
    mass = residual[..., -1]
    atol = 2e-6 + 32 * torch.finfo(torch.float32).eps * (mass + removed).abs()
    total = expected.float()[..., None] * math.sqrt(2 * c.dh)
    check(
        bool((mass >= -atol).all())
        and torch.allclose(mass.sum(-1), total.expand_as(mass[..., 0]), rtol=2e-5, atol=2e-5),
        "invalid feature mass",
    )
    check(
        torch.equal(k, carry.keys.token_read(reads))
        and torch.equal(v, carry.values.token_read(reads))
        and torch.equal(copy.ids, carry.copy_ids.fetch(pair).long().flatten(2)),
        "read missed the chosen absolute pages",
    )


def _causal(model, prepared, gold):
    """Native branch of shared_reader.reader.Ready.causal, including the learned pointer."""
    out = []
    for k in range(32):
        x = gold.clone()
        x[:, :, k:] = model.cfg.mask_id
        h, _, _ = model.denoise(x, x.new_full((2, 8), 4 - k // 8), *prepared)
        logits = slot_logits(model, h, prepared[2], k).flatten(0, 1)
        check(logits.dtype == torch.float32, "expected FP32 vocabulary scores")
        out.append(F.cross_entropy(logits, gold[:, :, k].flatten(), reduction="none"))
        del logits, h
    loss = torch.stack(out, -1).double().view(2, 8, 32)
    check(bool(torch.isfinite(loss).all()), "nonfinite causal loss")
    return loss


def _compare(cells, losses, same):
    for a, b in (("FF", "RF"), ("FR", "RR")):
        # State cannot alter exact K/V, support, or the trained pointer.
        _, k, v, valid, _, copy = cells[a][2]
        _, kk, vv, ok, _, pointer = cells[b][2]
        check(
            all(
                torch.equal(x, y)
                for x, y in zip((k, v, valid, *copy), (kk, vv, ok, *pointer), strict=True)
            ),
            "state changed the exact read",
        )
    for a, b in (("FF", "FR"), ("RF", "RR")):
        check(torch.equal(cells[a][1], cells[b][1]), "search changed the plan")
        first = tree_flatten(cells[a][2])[0]
        second = tree_flatten(cells[b][2])[0]
        check(
            all(torch.equal(x[same], y[same]) for x, y in zip(first, second, strict=True))
            and torch.equal(losses[a][same], losses[b][same]),
            "unchanged pair changed the bank or the scores",
        )


def score(model, docs):
    """Return per-slot causal NLLs in FF/RF/FR/RR order and two absolute page-pair tensors."""
    seq = _inputs(model, docs)
    pages = seq.view(2, -1, 16)
    full, short = (
        torch.stack([_lookup(pages[:, :cut], start, model.cfg.text_vocab) for cut in _CUTS], 1)
        for start in (0, _START)
    )
    offset = _CUTS.start * 16
    past = model.commit(seq[:, :offset])
    before = _stamp(past)
    recent = state.recent(past, _START)
    check(
        all(
            getattr(past, k) is getattr(recent, k)
            for k in past._fields
            if k not in ("full", "prior")
        ),
        "state reconstruction changed the long prefix",
    )
    rebuilt = _stamp((recent.full, recent.prior))
    limited = bind(
        network.Model.prepare,
        memory=SimpleNamespace(partition=partial(state.partition, start=_START)),
    )
    # As in the native suffix path, each block is encoded only for later reads.
    # Keep the absolute offset, hidden carry, archive and rotations in all arms.
    blocks = seq[:, offset:].view(2, 8, 32)
    rot = model.rotation(blocks, offset)
    cells = {}
    native = None
    for label in ("FF", "RF", "FR", "RR"):
        linear = label[0] == "R"
        pair = full if label[1] == "F" else short
        diagnostics = None if label[1] == "F" else {"force": short.clone()}
        prepare = partial(limited, model) if linear else model.prepare
        plan, bank, chosen, aux, carry = prepare(
            blocks, rot, False, False, recent if linear else past, diagnostics=diagnostics
        )
        check(
            aux is None
            and chosen.dtype == torch.long
            and torch.equal(chosen, pair)
            and (diagnostics is None or torch.equal(diagnostics["shortlist"][..., :2], full)),
            "prepared pair does not agree with the visible prefix",
        )
        _check_read(model.cfg, plan, bank, pair, _START if linear else 0, carry)
        encoded = _stamp(carry._replace(full=None, prior=None))
        if label == "FF":
            native = encoded
        check(native == encoded, "suffix encoder or archive changed")
        del carry
        cells[label] = rot, plan, bank

    check(
        _stamp(past) == before and _stamp((recent.full, recent.prior)) == rebuilt,
        "prefix mutated during preparation",
    )
    losses = {label: _causal(model, prepared, blocks) for label, prepared in cells.items()}
    _compare(cells, losses, (full == short).all(-1))
    return losses, full, short
