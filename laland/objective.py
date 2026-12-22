"""Paired supervision, source-page replay and segmented backpropagation."""

import random
from collections import Counter
from contextlib import nullcontext
from dataclasses import fields

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .memory import unit
from .model import Condition, Stream, cosine
from .telemetry import active


def eligible(example, stride, rng):
    """(prefix length, active slots). Never mix different masked regions."""
    if not stride:
        return []
    phase = rng.randrange(stride)
    blocks = []
    i = 1
    count = 0
    while i < len(example.ids):
        if not example.mask[i]:
            i += 1
            continue
        end = i + 1
        while end < len(example.ids) and example.mask[end] and end not in example.answers:
            end += 1
        for start in range(i, end, 16):
            if count % stride == phase or start in example.answers:
                blocks.append((start, min(16, end - start)))
            count += 1
        i = end
    return blocks


def remote(example, pos, history):
    groups = max(0, (pos // 16 - history["recent_retained_min_when_full"]) // 8)
    return sorted(
        {
            x // 128
            for x in example.answers.get(pos, [])
            if groups - history["archive_pages"] <= x // 128 < groups
        }
    )


def plan(examples, row, c, variant):
    rng = random.Random(c["training"]["seed"] + row["step"])
    stride = row["auxiliary_block_stride"] if variant != "baseline" else 0
    totals = Counter()
    tasks = []
    for ex in examples:
        blocks = eligible(ex, stride, rng)
        if variant == "baseline" or not row["backbone_frozen"]:
            totals["ar"] += sum(ex.mask[1:])
        for pos, n in blocks:
            totals["block_ce"] += n
            if variant not in ("sparse", "iterative"):
                totals["velocity"] += n
            if variant != "no_history" and remote(ex, pos, c["history"]):
                totals["router"] += 1
        tasks.append((ex, blocks))
    return tasks, totals


@torch.no_grad()
def calibrate(model, corpus, samples=64, limit=1024):
    """Fit frozen uncentered bases and a global coordinate scale on train only."""
    b = model.backbone
    device = b.embed.weight.device
    size = model.probes.P.size(1)
    cov = [torch.zeros(size, size, device=device) for _ in range(2)]
    ids = []
    sources = model.config["training"]["schedule"][0]["quota_tokens"]
    available = [k for k, n in sources.items() if n]
    for i in range(samples):
        doc = corpus.get(available[i % len(available)], "train", i // len(available))
        if doc is None or len(doc["ids"]) < 32:
            continue
        x = torch.tensor([doc["ids"][:limit]], device=device)
        ids.append(x)
        _, _, q, r = b(x, teacher=True)
        for gram, z in zip(cov, (q, r)):
            z = unit(z[0])
            gram.add_(z.T @ z)
    if not ids:
        raise ValueError("Calibration needs training documents with at least 32 tokens")
    for gram, weight in zip(cov, (model.probes.U.T, model.probes.P)):
        vectors = torch.linalg.eigh(gram.double()).eigenvectors
        weight.copy_(vectors[:, -len(weight) :].flip(1).T)
    model.probes.scale.fill_(1.0)
    squares = []
    for x in ids:
        s = Stream()
        model.commit(x[:, :-16], s)
        cond = model.condition(s)
        future = model.commit(x[:, -16:], s)[2]
        squares.append(model.target(cond, future).square().mean())
    scale = torch.stack(squares).mean().sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise FloatingPointError("invalid probe calibration")
    model.probes.scale.copy_(scale)


def ce_sum(model, x, y):
    # Recompute vocabulary tiles in backward so the full logits are never retained.
    def loss(h, tokens):
        return F.cross_entropy(model.logits(h), tokens, reduction="sum", ignore_index=-100)

    return sum(
        checkpoint(loss, h, t, use_reentrant=False)
        for h, t in zip(x.flatten(0, 1).split(256), y.flatten().split(256))
    )


def paired(model, cond, reads, targets):
    """Uniform velocity loss and an independent low-noise reconstruction for CE."""
    if model.variant in ("sparse", "iterative"):
        return {"block_ce": ce_sum(model, model.sample(cond), targets)}
    z = model.target(cond, reads)
    batch = len(z)
    ctx = model.denoiser.context(cond)
    time = torch.rand(batch, device=z.device)
    a, b = cosine(time)
    eps = torch.randn_like(z)
    v = model.denoiser(a * z + b * eps, time, ctx)
    errors = (v - (a * eps - b * z)).square().mean(-1)
    mse = errors.masked_fill(targets == -100, 0).sum()
    mix = model.config["training"]["paired_decoder_conditioning"]
    with torch.no_grad():
        choice = torch.rand(batch, 1, 1, device=z.device)
        t = torch.rand_like(time) * mix["paired_max_time"]
        a, b = cosine(t)
        noisy = a * z + b * torch.randn_like(z)
        estimate = a * noisy - b * model.denoiser(noisy, t, ctx)
        latent = torch.where(choice < mix["clean"], z, estimate)
        latent = latent.masked_fill(choice >= 1 - mix["absent"], 0.0)
    return {"block_ce": ce_sum(model, model.decode(cond, latent), targets), "velocity": mse}


def replay(model, ids, starts, page):
    """Recover a detached segment's selected key with gradients through the source."""
    begin = page * 128
    pos = max(i for i in starts if i <= begin)
    cache = starts[pos]
    if cache:
        cache = [(s.to(ids.device), t.to(ids.device)) for s, t in cache]
    if pos < begin:
        with torch.no_grad():
            cache = model.backbone(ids[:, pos:begin], cache, teacher=True)[1]
    r = model.backbone(ids[:, begin : begin + 128], cache, teacher=True)[3]
    records = unit(F.linear(r.unflatten(1, (8, 16)).mean(2), model.probes.P))
    keys = unit(model.router.key(records)).bfloat16()
    return model.router.compress(keys, records.bfloat16())[0][:, 0].float()


def routing_loss(model, stream, cond, positives, ids, starts, segment_start):
    h = stream.history
    first = h.total_pages - cond.scores.size(1)
    indexes = [p - first for p in positives]
    scores = cond.scores[0]
    # Replay old positives and the strongest competing page, without altering
    # the student's hard route or revealing any evidence offsets to it.
    if segment_start and model.backbone.embed.weight.requires_grad:
        ranking = scores.detach().argsort(descending=True).tolist()
        hard = next((j for j in ranking if j not in indexes), None)
        q = unit(model.router.query(cond.last).view(1, -1, h.keys.size(-1)))[:, 0]
        scores = scores.clone()
        # At most two positive pages and one competing page per boundary.
        metrics = active.get()
        if metrics is not None:
            metrics.counts["skipped_replays"] += max(0, len(indexes) - 2)
        selected = indexes[:2] + ([] if hard is None else [hard])
        for j in selected:
            page = first + j
            if page * 128 < segment_start:
                origin = max(k for k in starts if k <= page * 128)
                with (
                    metrics.replay((page + 1) * 128 - origin)
                    if metrics is not None
                    else nullcontext()
                ):
                    keys = replay(model, ids, starts, page)
                scores[j] = (q[:, None] * keys).sum(-1).amax() * model.router.spec[
                    "cosine_multiplier"
                ]
    return torch.logsumexp(scores, 0) - torch.logsumexp(scores[indexes], 0)


def segment_losses(
    model, teacher, stream, teacher_cache, ids, labels, start, end, blocks, ex, starts, train_ar
):
    features = []
    conditions = []
    losses = Counter()
    reads = []
    cursor = start
    for pos, n in [*blocks, (end, 0)]:
        if pos > cursor:
            h, _, r = model.commit(ids[:, cursor:pos], stream, history=teacher is not None)
            features.append(h)
            if teacher is model.backbone:
                reads.append(r.detach())
        cursor = pos
        if not n:
            break
        cond = model.condition(stream)
        conditions.append(cond)
        positives = remote(ex, pos, model.config["history"])
        if positives and model.variant != "no_history":
            losses["router"] += routing_loss(model, stream, cond, positives, ids, starts, start)
        # Drop the dense routing graph after scoring. Only fixed-width reads feed the decoder.
        cond.scores = cond.selected = None
    if train_ar:
        y = labels[:, start + 1 : end + 1]
        if y.numel():
            losses["ar"] = ce_sum(model, torch.cat(features, 1)[:, : y.size(1)], y)
    if teacher is not None and teacher is not model.backbone:
        with torch.no_grad():
            _, teacher_cache, _, r = teacher(ids[:, start:end], teacher_cache, teacher=True)
            reads = [r]
    if blocks:
        future = torch.cat(reads, 1)
        targets = torch.cat(
            [F.pad(labels[:, p : p + n], (0, 16 - n), value=-100) for p, n in blocks]
        )
        gold = torch.cat(
            [F.pad(future[:, p - start : p - start + n], (0, 0, 0, 16 - n)) for p, n in blocks]
        )
        # Page sets vary across boundaries. Only the fixed-width tensors are batched.
        cond = Condition(
            *(torch.cat([getattr(c, f.name) for c in conditions]) for f in fields(Condition)[:3]),
            None,
            None,
        )
        losses.update(paired(model, cond, gold, targets))
    return losses, teacher_cache


def backward_example(model, teacher, task, totals, segment, amp, parallel=None, seed=None):
    """Carry clean states through TBPTT. Keep answer spans within one segment."""
    ex, blocks = task
    device = model.backbone.embed.weight.device
    ids = torch.tensor([ex.ids], device=device)
    labels = ids.masked_fill(~torch.tensor([ex.mask], device=device), -100)
    weights = model.config["training"]["loss_weights_joint"]
    starts = {0: None}
    stream = Stream()
    teacher_cache = None
    sums = Counter()
    start = idx = number = 0
    pending = None
    width = parallel.size if parallel else 1
    while start < len(ex.ids):
        if start and ex.answers:
            starts[start] = [(s.cpu(), t.cpu()) for s, t in stream.cache[: model.backbone.tap + 1]]
            metrics = active.get()
            if metrics is not None and device.type == "cuda":
                metrics.counts["host_cache_bytes"] += sum(
                    x.numel() * x.element_size() for pair in starts[start] for x in pair
                )
        end = min(len(ex.ids), start + segment)
        first = idx
        while idx < len(blocks) and blocks[idx][0] < end:
            p, n = blocks[idx]
            if p + n > end:
                end = p
                break
            idx += 1
        owner = number % width
        if parallel is None or parallel.rank == owner:
            if seed is not None and first < idx:
                torch.manual_seed(seed + number)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                losses, teacher_cache = segment_losses(
                    model,
                    teacher,
                    stream,
                    teacher_cache,
                    ids,
                    labels,
                    start,
                    end,
                    blocks[first:idx],
                    ex,
                    starts,
                    totals["ar"] > 0,
                )
                loss = sum(v * weights[k] / totals[k] for k, v in losses.items() if totals[k])
            pending = loss
            for k, v in losses.items():
                sums[k] += v.detach()
            stream.detach()
            del losses, loss
        if parallel is not None and end < len(ex.ids):
            stream, teacher_cache = parallel.transfer(owner, stream, teacher_cache, device)
        # One graph per rank at most. All ranks in the wave backpropagate concurrently.
        if owner + 1 == width or end == len(ex.ids):
            if torch.is_tensor(pending) and pending.requires_grad:
                pending.backward()
            pending = None
        number += 1
        start = end
    return sums
