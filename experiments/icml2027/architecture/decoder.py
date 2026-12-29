"""Same weights and vocabulary for masked-block and left-to-right decoding."""

import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import model as block
from .refinement import row_seeds


def corruption(ids, answers, seed, steps=4, decoder="diffusion"):
    if decoder == "diffusion":
        return block.corruption(ids, answers, seed, steps)
    if decoder != "ar":
        raise ValueError("decoder must be diffusion or ar")
    a = answers.bool().view(len(ids), -1, 32)
    linked = a.any((1, 2))[:, None, None]
    weight = torch.where(linked, a.float(), torch.ones_like(a, dtype=torch.float32))
    return torch.zeros_like(a), ids.new_ones(a.shape[:2]), weight


def causal_layer(layer, x, rot, bank):
    """Exact masked GQA plus a single shared linear history. x is already right shifted."""
    c = layer.c
    b, s, t, d = x.shape
    heads = c.kv_heads
    width = heads * c.dh
    q, k, v = layer.qkv(layer.pre(x)).split((d, width, width), -1)
    q, k, v = [a.view(b, s, t, -1, c.dh).transpose(2, 3) for a in (q, k, v)]
    q, k = block.rope_rms(q, rot), block.rope_rms(k, rot)
    log_c = 0.5 + 3 * torch.tanh(
        (q.float() * layer.gamma[None, None, :, None, :]).sum(-1, keepdim=True) / math.sqrt(c.dh)
    )
    state, rk, rv, ok, bg = bank
    with block.fp32(x):
        idx = torch.arange(t, device=x.device)
        if c.adjusted:
            exact = ok.sum(-1, keepdim=True) + idx + 1
            ratio = (exact.float() / bg.clamp_min(1)[..., None]).clamp_max(1)
            log_c = log_c + ratio.log()[:, :, None, :, None]
        g = block.gq(q.float(), heads)
        raw = block.phi(g) @ state
        present = (bg > 0)[:, :, None, None, None]
        num = torch.where(present, raw[..., :-1], 0.0)
        mass = torch.where(present, raw[..., -1:], 1.0).clamp_min(1e-12)
        keys = torch.cat((rk, k), 3)
        values = torch.cat((rv, v), 3)
        scores = (g @ keys.float().transpose(-1, -2)) / math.sqrt(c.dh)
        triangle = (idx[None, :] <= idx[:, None]).repeat(c.n_heads // heads, 1)
        scores = scores.masked_fill(~F.pad(ok, (0, t), value=True)[:, :, None, None, :], -torch.inf)
        scores = scores.masked_fill(~F.pad(triangle, (rk.size(3), 0), value=True), -torch.inf)
        exact = F.softmax(scores, -1) @ values.float()
        log_a = torch.logsumexp(scores, -1, keepdim=True)
        log_f = (mass.log() + block.gq(log_c.float(), heads)).masked_fill(~present, -torch.inf)
        total = torch.logaddexp(log_a, log_f)
        frac = (log_f - total).exp()
        y = (frac * (num / mass) + (log_a - total).exp() * exact).reshape_as(q).to(q.dtype)
    x = x + layer.out(y.transpose(2, 3).reshape(b, s, t, d))
    a, u = layer.gate_up(layer.mid(x)).chunk(2, -1)
    x = x + layer.down(F.silu(a) * u)
    return x, (q.detach(), k.detach(), v.detach(), log_c.detach()), frac.detach().mean()


def ar_denoise(model, noisy, rot, plan, bank, ck, keep_body=0, stream_checkpoint=None):
    # A learned boundary symbol is followed by exactly slots 0..30. Current
    # clean tokens cannot enter their own logits through either residual path.
    x = model.embed(F.pad(noisy[..., :-1], (1, 0), value=model.cfg.mask_id)) + plan
    for i, layer in enumerate(model.body):
        if ck and i >= keep_body and stream_checkpoint is not None:
            x, anchor, mass = stream_checkpoint(causal_layer, layer, x, rot, bank)
        elif ck and i >= keep_body:
            x, anchor, mass = checkpoint(
                causal_layer, layer, x, rot, bank, use_reentrant=False, preserve_rng_state=False
            )
        else:
            x, anchor, mass = causal_layer(layer, x, rot, bank)
    return model.final(x), anchor, mass


@torch.no_grad()
def predict(
    model,
    state,
    greedy=True,
    seed=42,
    generate=True,
    diagnostics=None,
    prefix=None,
    return_state=False,
):
    """Score the first unknown slot and optionally complete one clamped block."""
    c = model.cfg
    dev = model.bos.device
    if prefix is not None:
        prefix = prefix.to(device=dev)
        if prefix.ndim == 1:
            prefix = prefix[None]
        if prefix.ndim != 2 or prefix.size(1) >= 32 or prefix.dtype != torch.long:
            raise ValueError("prefix must be a long tensor of 0..31 slots")
        if (prefix < 0).any() or (prefix >= c.text_vocab).any():
            raise ValueError("prefix contains invalid text")
    batch = len(state.last) if state is not None else (1 if prefix is None else len(prefix))
    offset = 0 if state is None else state.keys.size(1) * 16
    if offset + 32 > c.max_seq or (prefix is not None and len(prefix) != batch):
        raise ValueError("no room for a full block or prefix batch mismatch")
    if return_state and not generate:
        raise ValueError("cannot commit an unfinished block")
    y = torch.full((batch, 1, 32), c.mask_id, dtype=torch.long, device=dev)
    start = 0 if prefix is None else prefix.size(1)
    if prefix is not None:
        y[:, 0, :start] = prefix
    rot = model.rotation(y, offset)
    plan, bank, pages, _, probe = model.prepare(
        y, rot, False, False, state, diagnostics=diagnostics, seeds=seed, read_only=True
    )
    first = None
    rng = None
    ar = c.decoder == "ar"
    copying = bool(c.copy_dim and len(bank) > 5)
    for step in range(start, 32) if ar else range((32 - start + 7) // 8, 0, -1):
        t = y.new_full((batch, 1), 1 if ar else step)
        h, _, mass = model.denoise(y, t, rot, plan, bank)
        if first is None:
            first = (
                model.score_slots(h, bank, (slice(None), 0, start))
                if copying
                else model.logits(h[:, 0, start])
            )
            if not generate:
                return first, None, pages[:, 0], mass
            if not ar or not greedy:
                rng = [
                    torch.Generator(device=dev).manual_seed(i)
                    for i in row_seeds(seed, batch, dev).cpu().tolist()
                ]
        if ar:
            reveal = torch.zeros_like(y, dtype=torch.bool)
            reveal[:, :, step] = True
        else:
            u = torch.stack([torch.rand((1, 32), device=dev, generator=g) for g in rng])
            reveal = (y == c.mask_id) & (u < 1 / step)
        if copying:
            selected = model.score_slots(h, bank, reveal)
            if greedy:
                y[reveal] = selected.argmax(-1)
            else:
                lengths = reveal.sum((1, 2)).cpu().tolist()
                for i, (g, logits) in enumerate(zip(rng, selected.split(lengths), strict=True)):
                    if logits.size(0):
                        y[i][reveal[i]] = torch.multinomial(
                            logits.softmax(-1), 1, generator=g
                        ).flatten()
        elif greedy:
            y[reveal] = model.logits(h[reveal]).argmax(-1)
        else:
            for i, g in enumerate(rng):
                logits = model.logits(h[i][reveal[i]])
                if logits.size(0):
                    y[i][reveal[i]] = torch.multinomial(
                        logits.softmax(-1), 1, generator=g
                    ).flatten()
    outputs = (first, y[:, 0], pages[:, 0], mass)
    if return_state:
        # Reuse the one retrieval and refinement, commit only the completed block.
        committed = model.prepare(
            y, rot, False, False, state, True, seeds=seed, prepared_latent=probe.proposals
        )
        outputs = (*outputs, committed)
    return outputs
