"""Prefix-safe scoring and generation for batch-aligned 32-token block models."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from data import check


@dataclass(frozen=True)
class Context:
    state: object
    prefix: torch.Tensor
    seeds: tuple
    length: int


def _check_ids(m, x):
    check(
        not m.training
        and x.ndim == 2
        and len(x) > 0
        and x.size(1) > 0
        and x.dtype == torch.long
        and x.device == m.bos.device
        and bool(((x >= 0) & (x < m.cfg.text_vocab)).all()),
        "clean text required",
    )


def _commit(m, x, state, seeds):
    if hasattr(m.cfg, "decoder"):
        return m.commit(x, state, seeds=seeds)
    return m.commit(x, state)


@torch.no_grad()
def prefill(m, prompt, seeds=42):
    """One prompt per row, aligned by true length with no artificial padding."""
    _check_ids(m, prompt)
    n = prompt.size(1)
    check(n < m.cfg.max_seq, "no capacity for next token")
    if type(seeds) is int:
        seeds = (seeds,) * len(prompt)
    seeds = tuple(seeds)
    check(
        len(seeds) == len(prompt) and all(type(i) is int and 0 <= i < 2**32 for i in seeds),
        "row seeds",
    )
    aligned = n - n % 32
    state = _commit(m, prompt[:, :aligned], None, seeds) if aligned else None
    return Context(state, prompt[:, aligned:].clone(), seeds, n)


def _pilot_read(m, ctx, generate, diag):
    """Clamp incomplete prompts on the historical diffusion decoder."""
    batch, k = ctx.prefix.shape
    y = ctx.prefix.new_full((batch, 1, 32), m.cfg.mask_id)
    y[:, 0, :k] = ctx.prefix
    rot = m.rotation(y, ctx.length - k)
    plan, bank, pages, aux, _ = m.prepare(y, rot, False, True, ctx.state, diagnostics=diag)
    diag["shortlist"] = aux[1]
    pos = (ctx.length - k) // 16
    if "regions" in diag:
        regions = diag["regions"]
        current = regions.new_full((batch, 1, 1), pos // 8)
        coarse = torch.cat((regions, current), 2)
        fine = (8 * coarse.unsqueeze(-1) + torch.arange(8, device=y.device)).flatten(2)
        diag["candidates"] = fine.masked_fill((fine < 0) | (fine >= pos - 1), -1)
    rng = [torch.Generator(device=y.device).manual_seed(seed) for seed in ctx.seeds]
    first = None
    for step in range(4 - k // 8, 0, -1):
        h, _, mass = m.denoise(y, y.new_full((batch, 1), step), rot, plan, bank)
        if first is None:
            first = m.logits(h[:, 0, k])
            if not generate:
                return first, None, pages[:, 0], mass, None
        u = torch.stack([torch.rand((1, 32), device=y.device, generator=g) for g in rng])
        reveal = (y == m.cfg.mask_id) & (u < 1 / step)
        y[reveal] = m.logits(h[reveal]).argmax(-1)
    return first, y[:, 0], pages[:, 0], mass, m.commit(y[:, 0], ctx.state)


@torch.no_grad()
def read(m, ctx, generate=False):
    """Evaluate the actual deployed route. Accepts no labels, forced pages or controls."""
    check(0 <= ctx.prefix.size(1) < 32 and ctx.length < m.cfg.max_seq, "out of context")
    diag = {}
    if hasattr(m.cfg, "decoder"):
        result = m.predict(
            ctx.state,
            seed=ctx.seeds,
            generate=generate,
            prefix=ctx.prefix,
            diagnostics=diag,
            return_state=generate,
        )
        first, tokens, pages, mass = result[:4]
        state = result[4] if generate else None
    else:
        first, tokens, pages, mass, state = _pilot_read(m, ctx, generate, diag)
    check(
        bool(torch.isfinite(first).all()) and bool(torch.isfinite(mass).all()), "nonfinite logits"
    )
    if generate:
        _check_ids(m, tokens)
        check(
            tokens.shape == (len(ctx.prefix), 32)
            and torch.equal(tokens[:, : ctx.prefix.size(1)], ctx.prefix),
            "prompt altered",
        )
    return first, tokens, pages, diag, state


def _advance(m, ctx, token):
    suffix = torch.cat((ctx.prefix, token[:, None]), 1)
    state = ctx.state
    if suffix.size(1) == 32:
        state = _commit(m, suffix, state, ctx.seeds)
        suffix = suffix[:, :0]
    return Context(state, suffix, ctx.seeds, ctx.length + 1)


@torch.no_grad()
def continuation_nll(m, ctx, target):
    """Return token-level negative log probabilities of the strict continuation."""
    _check_ids(m, target)
    check(
        len(target) == len(ctx.prefix) and ctx.length + target.size(1) <= m.cfg.max_seq,
        "continuation length",
    )
    losses = []
    for j in range(target.size(1)):
        first = read(m, ctx)[0]
        losses.append(F.cross_entropy(first, target[:, j], reduction="none"))
        if j + 1 != target.size(1):
            ctx = _advance(m, ctx, target[:, j])
    result = torch.stack(losses, dim=1)
    check(bool(torch.isfinite(result).all()), "invalid continuation")
    return result


@torch.no_grad()
def choose(m, ctx, options, normalization):
    """Options have a common batch and may have different continuation lengths."""
    check(normalization in ("sum", "mean") and len(options) >= 2, "declare choice normalization")
    for option in options:
        _check_ids(m, option)
        check(len(option) == len(ctx.prefix), "unmatched choices")
    if all(x.size(1) == 1 for x in options):
        first = read(m, ctx)[0]
        scores = -first.log_softmax(-1).gather(-1, torch.cat(options, dim=1))
    else:
        scores = torch.stack(
            [getattr(continuation_nll(m, ctx, x), normalization)(1) for x in options], 1
        )
    return scores.argmin(-1), scores


@torch.no_grad()
def generate(m, ctx, limit, eos=None, first_block=None):
    """Greedy generation. Measure TTFT on delivery of the first complete output block.

    Return content without EOS, whether EOS was observed, and physical slot count.
    A completed row stays in the batch until the remaining rows finish.
    """
    check(
        type(limit) is int and 0 < limit <= m.cfg.max_seq - ctx.length,
        "would truncate prompt or answer",
    )
    check(eos is None or type(eos) is int and 0 <= eos < m.cfg.text_vocab, "invalid EOS")
    seeds = ctx.seeds
    output = [[] for _ in seeds]
    done = [False] * len(seeds)
    billed = 0
    block = 0
    while not all(done) and max(map(len, output)) < limit:
        _, y, _, _, state = read(m, ctx, generate=True)
        start = ctx.prefix.size(1)
        emitted = y[:, start:].tolist()
        if not block and first_block is not None:
            first_block()
        billed += len(emitted) * (32 - start)
        for i, row in enumerate(emitted):
            if done[i]:
                continue
            for token in row:
                if len(output[i]) == limit:
                    break
                if token == eos:
                    done[i] = True
                    break
                output[i].append(token)
        block += 1
        ctx = Context(
            state,
            y[:, :0],
            tuple((seed + block * 1000003) % 2**32 for seed in seeds),
            ctx.length + 32 - start,
        )
    return output, done, billed
