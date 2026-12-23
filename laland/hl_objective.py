"""Position-weighted losses. The frozen teacher is used only to form auxiliary targets."""

import math
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .hl_config import seed
from .hl_data import domain
from .hl_model import noise


def collate(pieces, device):
    # No left padding. The padded suffix and its state are discarded after this call.
    n = max(len(p["ids"]) for p in pieces)
    ids = torch.zeros(len(pieces), n, dtype=torch.long, device=device)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for i, p in enumerate(pieces):
        size = len(p["ids"])
        ids[i, :size] = torch.as_tensor(p["ids"], device=device)
        valid[i, 1:size] = torch.as_tensor(p["active"][1:], device=device)
    return ids, valid


def chunk_ce(h, weight, ids, valid, chunk=64):
    """Project only active shifted rows. Recompute logits in backward."""

    def score(x, w, y):
        return F.cross_entropy(F.linear(x, w).float(), y, reduction="none")

    mask = valid[:, 1:]
    x = h[:, :-1][mask]
    labels = ids[:, 1:][mask]
    loss = []
    for start in range(0, len(x), chunk):
        args = (x[start : start + chunk], weight, labels[start : start + chunk])
        loss.append(
            checkpoint(score, *args, use_reentrant=False)
            if torch.is_grad_enabled()
            else score(*args)
        )
    if not loss:
        return h.sum((1, 2)) * 0
    return h.new_zeros(mask.shape, dtype=torch.float32).masked_scatter(mask, torch.cat(loss)).sum(1)


@torch.no_grad()
def calibration(teacher, corpus, config, device, limit=32768):
    """Exact covariance of a fixed training prefix. Never read held-out records."""
    samples = []
    count = 0
    for i in range(corpus.windows("train")):
        for part in corpus.window(i):
            ids = torch.tensor(part["ids"][: limit - count], device=device)[None]
            x = teacher(ids)[0].float().cpu()
            samples.append(x)
            count += len(x)
            if count >= limit:
                break
        if count >= limit:
            break
    x = torch.cat(samples)
    if count <= config["plan"]:
        raise ValueError("Too few calibration tokens")
    mean = x.mean(0)
    cov = (x - mean).T @ (x - mean) / (count - 1)
    eig, basis = torch.linalg.eigh(cov.double())
    k = config["plan"]
    return dict(
        mean=mean,
        basis=basis[:, -k:].float(),
        scale=eig[-k:].clamp_min(1e-8).sqrt().float(),
        count=count,
        layer="L.final",
        data=corpus.digest,
    )


@torch.no_grad()
def targets(teacher, pca, ids):
    with torch.autocast(ids.device.type, enabled=False):
        return ((teacher(ids).float() - pca["mean"]) @ pca["basis"]) / pca["scale"]


def velocity_loss(pair, ctx, state, clean, valid):
    """No target-dependent tensor enters Pair.hidden."""
    b, a, _ = ctx.shape
    k = state.stride
    pad = a * k + 1 - clean.size(1)
    z = F.pad(clean[:, 1:].detach(), (0, 0, 0, pad)).reshape(b * a, k, -1)
    mask = F.pad(valid[:, 1:], (0, pad)).reshape(b * a, k)
    z = z.masked_fill(~mask[:, :, None], 0)
    eps = noise(state, a, z.size(-1), z.device, "velocity")
    times = [
        (seed("time", state.seed, doc, off + i * k, state.draw) % 16777215 + 0.5) / 16777216
        for doc, off in zip(state.documents, state.offsets)
        for i in range(a)
    ]
    t = torch.tensor(times, device=z.device)
    theta = t[:, None, None] * (math.pi / 2)
    v = theta.cos() * eps - theta.sin() * z
    sampled = theta.cos() * z + theta.sin() * eps
    prediction, *_ = pair.high.refiner.velocity(sampled, ctx.flatten(0, 1), t)
    return ((prediction - v).square().mean(-1) * mask).sum()


class Objective(nn.Module):
    def __init__(self, pair):
        super().__init__()
        self.pair = pair

    def forward(self, ids, valid, documents, offsets, random_seed, draw, clean=None):
        pair = self.pair
        s = pair.initial(len(ids), documents, offsets, random_seed, draw)
        h, end, ctx, plan = pair.hidden(ids, s, False)
        ce = chunk_ce(h, pair.low.embed.weight, ids, valid)
        aux = ce.new_zeros(())
        if clean is not None:
            if pair.variant != "diffusion":
                raise ValueError("Teacher requires diffusion")
            aux = velocity_loss(pair, ctx, s, clean, valid)
        norm = (
            plan.detach().float().square().mean().sqrt() if plan is not None else ce.new_zeros(())
        )
        hits = (
            (end.selected >= 0).any(-1).float().mean()
            if end.selected is not None
            else ce.new_zeros(())
        )
        return ce, aux, norm, hits


def group_parameters(pair):
    """Capture ownership before wrapping. use_orig_params preserves optimizer handles."""
    groups = defaultdict(list)
    seen = set()
    for name, param in pair.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in seen:
            raise ValueError("Duplicate optimizer parameter")
        seen.add(id(param))
        owner = (
            "L"
            if name.startswith("low.")
            else "H"
            if name.startswith("high.layers.")
            else "interface"
        )
        decay = param.ndim >= 2 and not name.endswith(".slot")
        groups[owner, decay].append(param)
    if seen != {id(p) for p in pair.parameters() if p.requires_grad}:
        raise ValueError("Missing parameter")
    return [
        dict(params=ps, owner=o, weight_decay=0.1 if d else 0.0) for (o, d), ps in groups.items()
    ]


def rates(step, horizon, branch=0, warm=200):
    def multiplier(age):
        if age <= 0:
            return 0.0
        progress = max(0.0, (step - 0.9 * horizon) / (0.1 * horizon))
        return min(1.0, age / warm) * (0.55 + 0.45 * math.cos(math.pi * progress))

    return 2e-4 * multiplier(step), 3e-4 * multiplier(step - branch)


def group_batch(pieces):
    groups = defaultdict(list)
    for part in pieces:
        groups[(len(part["ids"]) - 1).bit_length()].append(part)
    return groups


def counts(pieces):
    out = defaultdict(int)
    for p in pieces:
        out[domain(p["source"])] += int(sum(p["active"][1:]))
    return dict(out)
