"""Share the cued F1/F2 decoder, then re-score native addresses from its actual queries."""

from contextlib import contextmanager
import math
from typing import NamedTuple

import torch

import model as block
from cycle_three.model import Address
from cycle_two.reader import rms
from iterative.reader import flatten_heads
from donor_65.members import require
from copy_state.dense import addresses
from cued_gate import VERSION


@contextmanager
def trace(refiner):
    """Read-only, inference-only, private model, single CPU thread."""
    require(not refiner.training and not torch.is_grad_enabled(), "evaluation only")
    queries, gates = [], []
    handles = []
    try:
        for layer, values in ((refiner.query, queries), (refiner.gates, gates)):

            def record(module, inputs, out, store=values):
                store.append(out)

            handles.append(layer.register_forward_hook(record))
        yield queries, gates
    finally:
        for handle in handles:
            handle.remove()


def rebuild(m, carry, pages, recent, streams):
    """Keep both trained queries and every primary state. Change only the pointer's sources."""
    c, r = m.cfg, m.refiner
    q, gates = streams
    require(
        len(q) == len(gates) == c.rounds
        and c.rounds in (1, 2)
        and c.page_size == 16
        and c.block_size == 32
        and not c.hierarchy,
        "unexpected query count or reader",
    )
    b, n, k = pages.shape
    pos = carry.values.size(1) - n * 2 + 2 * torch.arange(n, device=pages.device)
    local = (pos - 1)[None, :, None].expand(b, -1, -1)
    require(
        k == 2
        and ((pages >= 0) & (pages < local)).all()
        and (pages[:, :, 0] != pages[:, :, 1]).all(),
        "noncausal pair",
    )
    spans = torch.cat([local, pages], -1)
    valid = block.valid_tokens(spans, 16)
    values = carry.values.token_read(spans)
    copied = m.copy_head.prepare(carry.copy_ids, pages, values, valid, False)

    def heads(x):
        return x.unflatten(-1, (c.kv_heads, c.dh)).transpose(2, 3)

    keys = rms(heads(r.key(flatten_heads(values))))

    def score(query):
        with block.fp32(query):
            att = (rms(heads(query)) @ keys.transpose(-1, -2)) / math.sqrt(c.dh)
            return att[..., 16:].sum(2)

    scores = score(q[0])
    pointer = gates[0].float().sigmoid().chunk(3, -1)[2]
    bias = pointer * scores / math.sqrt(c.kv_heads)
    if c.rounds == 2:
        shift = (gates[1].float() + c.correction_logit).sigmoid().chunk(3, -1)[2]
        bias = bias + shift * (score(q[1]) - scores) / math.sqrt(c.kv_heads)
    return Address(*copied, bias, recent)


class Evidence(NamedTuple):
    labels: torch.Tensor
    main: torch.Tensor
    alternate: torch.Tensor
    first: Address
    second: Address
    redirected: torch.Tensor
    native_pages: torch.Tensor
    primary_pages: torch.Tensor


@torch.inference_mode()
def encode(net, cued, x, *, audit=False):
    require(
        not net.training
        and not cued.training
        and cued.cfg.address_policy == VERSION
        and cued.cfg.alignment
        and cued.cfg.retrieval == "lexical"
        and cued.cfg.decoder == "ar"
        and cued.cfg.correction == "surviving"
        and x.dtype == torch.long
        and x.device.type == "cpu"
        and x.ndim == 2
        and x.size(0) == 1
        and x.size(1) > 4096
        and x.size(1) % 256 == 0,
        "unexpected shared-pointer reader",
    )
    prefix = net.commit(x[:, :-256])
    labels = x[:, -256:].reshape(1, 8, 32)
    rot = cued.rotation(labels, x.size(1) - 256)
    diag = {}
    with trace(cued.refiner) as streams:
        plan, bank, primary, _, carry = cued.prepare(
            labels, rot, False, False, prefix, diagnostics=diag
        )
    main, _, mass = cued.denoise(
        labels, labels.new_ones(labels.shape[:2]), rot, plan, bank
    )
    require(
        torch.isfinite(mass).all() and torch.isfinite(main).all(), "invalid main output"
    )
    native = diag["native_pair"]
    mask = diag["redirected"]
    require(
        torch.equal(primary, torch.where(mask[..., None], diag["local_pair"], native))
        and torch.equal(mask, (primary != native).any(-1)),
        "inconsistent gate",
    )
    first = bank[5]
    addresses(x, primary, first)
    if audit:
        check = rebuild(cued, carry, primary, first.recent, streams)
        require(
            all(torch.equal(a, b) for a, b in zip(first, check, strict=True)),
            "primary pointer or query reconstruction mismatch",
        )
    if not mask.any():
        return Evidence(labels, main, main, first, first, mask, native, primary)
    second = rebuild(cued, carry, native, first.recent, streams)
    addresses(x, native, second)
    h = main[..., : cued.cfg.d_model]
    align = cued.copy_head.adjustment(h, second.recent, labels, second)
    other = torch.cat([h, align], dim=-1)
    require(
        torch.equal(main[~mask], other[~mask])
        and all(
            torch.equal(a[~mask], b[~mask]) for a, b in zip(first, second, strict=True)
        ),
        "unchanged choice changed a prediction",
    )
    return Evidence(labels, main, other, first, second, mask, native, primary)
