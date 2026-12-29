"""H/L block pilot derived from LaLaLanD BF16 8fe745d model.py. PyTorch 2.8.
State is [batch, block, kv_head, 2*head_dim, head_dim+1] in FP32.
The final value column is a 1, so a single contraction also returns mass.
"""

import json, math
from dataclasses import dataclass
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class Config:
    name: str
    d_model: int
    n_heads: int
    kv_heads: int
    ffn: int
    encoder_layers: int
    denoiser_layers: int
    router_dim: int
    lr: float
    warmup_steps: int
    body_ffn: int = 1856
    embed_width: int = 256
    text_vocab: int = 248070
    adjusted: bool = False
    max_seq: int = 524288
    vocab_size: int = 248320
    mask_id: int = 248319
    block_size: int = 32
    page_size: int = 16
    steps: int = 4
    loops: int = 1
    rope_base: float = 10000.0
    router_weight: float = 0.05
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    ce_chunk: int = 256

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def __post_init__(self):
        if not 0 < self.text_vocab <= self.mask_id:
            raise ValueError("invalid text vocabulary")
        sizes = (
            self.body_ffn,
            self.embed_width,
            self.d_model,
            self.n_heads,
            self.kv_heads,
            self.ffn,
            self.router_dim,
            self.encoder_layers,
            self.denoiser_layers,
            self.max_seq,
            self.vocab_size,
            self.steps,
            self.loops,
            self.block_size,
            self.page_size,
            self.ce_chunk,
        )
        if not all(type(n) is int and n > 0 for n in sizes):
            raise ValueError("all model dimensions and counts must be positive integers")
        if type(self.mask_id) is not int or self.mask_id != self.vocab_size - 1 or self.mask_id < 1:
            raise ValueError("mask_id must be the last ID, following at least one clean token")
        if self.block_size != 32 or self.page_size != 16 or self.max_seq % self.block_size:
            raise ValueError("use 32-token blocks, 16-token pages and an aligned max_seq")
        if (
            self.d_model < 3
            or self.d_model % self.n_heads
            or self.n_heads % self.kv_heads
            or self.dh % 2
        ):
            raise ValueError("invalid grouped-query or rotary head dimensions")
        if not math.isfinite(self.rope_base) or self.rope_base <= 0:
            raise ValueError("rope_base must be positive and finite")

    @property
    def dh(self):
        return self.d_model // self.n_heads


def linear(d, out):
    return nn.Linear(d, out, bias=False)


class RMS(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x.float(), (x.size(-1),), self.weight.float(), 1e-6).to(x.dtype)


def fp32(x):
    return torch.autocast(device_type=x.device.type, enabled=False)


def phi(x):
    # Uniform vectors give a pair score of one.
    d = x.size(-1)
    return torch.cat((F.softmax(x.float(), -1), F.softmax(-x.float(), -1)), -1) * math.sqrt(d / 2)


def rope_rms(x, rot):
    with fp32(x):
        v = F.rms_norm(x.float(), (x.size(-1),), eps=1e-6)
        a, b = v.chunk(2, dim=-1)
        c, s = rot
        return torch.cat((a * c - b * s, b * c + a * s), -1).to(x.dtype)


def append_one(v):
    return F.pad(v.float(), (0, 1), value=1.0)


def state_of(k, v, valid=None):
    with fp32(k):
        f = phi(k)
        if valid is not None:
            f = f * valid[:, :, None, :, None]
        return f.transpose(-1, -2) @ append_one(v)


def preceding(x):
    # Exclusive by construction, never inclusive_cumsum - current.
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)


def exclusive_state(k, v):
    with fp32(k):
        return preceding(state_of(k, v)).cumsum(1, dtype=torch.float32)


def gq(q, h):
    # [B,S,Hq,T,D] -> [B,S,Hkv,G*T,D]
    return q.reshape(*q.shape[:2], h, -1, q.size(-1))


def pilot(adjusted=False):
    return Config("hl200", 640, 10, 2, 2048, 20, 8, 128, 3e-4, 64, adjusted=adjusted)


def tiny(adjusted=False):
    return Config("tiny", 32, 4, 2, 64, 2, 2, 16, 3e-4, 64, 64, 16, 96, adjusted, 16384, 100, 99)


def adjust(log_c, bg, exact):
    ratio = (exact.float() / bg.clamp_min(1)).clamp_max(1)
    return log_c + ratio.log()[:, :, None, None, None]


def read_partition(q, state, k, v, valid, log_scale, has_bg):
    """One exact partition and one calibrated linear partition. All math in FP32."""
    with fp32(q):
        g = gq(q.float(), k.size(2))
        raw = phi(g) @ state
        num, mass = raw[..., :-1], raw[..., -1:]
        present = has_bg[:, :, None, None, None]
        # An absent background must contribute exactly zero even when its
        # temporary subtraction buffer contains roundoff. Never form 0/0.
        mass = torch.where(present, mass, 1.0).clamp_min(1e-12)
        num = torch.where(present, num, 0.0)
        scores = (g @ k.float().transpose(-1, -2)) / math.sqrt(g.size(-1))
        if valid is not None:
            scores = scores.masked_fill(~valid[:, :, None, None, :], -torch.inf)
        exact = F.softmax(scores, -1) @ v.float()
        log_a = torch.logsumexp(scores, -1, keepdim=True)
        # Compute the smaller coefficient independently. 1-sigmoid(x)
        # rounds to zero for x around 17 in float32, losing the exact term.
        log_f = (mass.log() + gq(log_scale.float(), k.size(2))).masked_fill(~present, -torch.inf)
        log_z = torch.logaddexp(log_f, log_a)
        bg = (log_f - log_z).exp()
        local = (log_a - log_z).exp()
        return (bg * (num / mass) + local * exact).reshape_as(q).to(q.dtype), bg.detach().mean()


def pages(x):
    # [B,S,H,32,D] -> [B,2S,H,16,D]
    b, n, h, t, d = x.shape
    return x.reshape(b, n, h, 2, t // 2, d).transpose(2, 3).reshape(b, 2 * n, h, t // 2, d)


def gather(x, ids):
    b = torch.arange(x.size(0), device=x.device)[:, None, None]
    return x[b, ids.clamp_min(0)]


def page_read(x, ids):
    # [B,S,K,H,16,D] -> [B,S,H,K*16,D]
    return gather(x, ids).transpose(2, 3).flatten(3, 4)


def valid_tokens(ids, size):
    return (ids >= 0).repeat_interleave(size, dim=-1)


@torch.no_grad()
def candidates(q, keys, pos, diagnostics=None):
    """Top four complete 128-token regions plus visible pages of the open region."""
    b, s, _ = q.shape
    n = keys.size(1) // 8
    scores = q.new_empty((b, s, 0))
    ids = scores.long()
    with fp32(q):
        for i in range(0, n, 128):
            pool = keys[:, 8 * i : 8 * min(n, i + 128)].unflatten(1, (-1, 8)).mean(2)
            sim = q @ F.normalize(pool, dim=-1, eps=1e-6).transpose(1, 2)
            idx = torch.arange(i, i + pool.size(1), device=q.device)
            sim = sim.masked_fill((idx + 1) * 8 > pos[:, None], -torch.inf)
            scores = torch.cat([scores, sim], -1)
            ids = torch.cat([ids, idx.expand(b, s, -1)], -1)
            order = scores.argsort(dim=-1, descending=True, stable=True)[..., :4]
            scores = scores.gather(-1, order)
            ids = ids.gather(-1, order)
    ids = F.pad(ids.masked_fill(~scores.isfinite(), -1), (0, 4 - ids.size(-1)), value=-1)
    if diagnostics is not None:
        diagnostics["regions"] = ids
    coarse = torch.cat([ids, (pos // 8).view(1, -1, 1).expand(b, -1, -1)], -1)
    fine = (coarse.unsqueeze(-1) * 8 + torch.arange(8, device=q.device)).flatten(2)
    fine = fine.masked_fill((fine < 0) | (fine >= pos.view(1, -1, 1) - 1), -1)
    fine = fine.sort(-1).values
    logits = (q.unsqueeze(2) * gather(keys, fine)).sum(-1).masked_fill(fine < 0, -torch.inf)
    return fine.gather(-1, logits.argsort(dim=-1, descending=True, stable=True)[..., :16])


class Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.q, self.k = linear(c.d_model, c.router_dim), linear(c.d_model, c.router_dim)

    def forward(self, plan, keys, pos, diagnostics=None):
        q = F.normalize(self.q(plan.mean(2)).float(), dim=-1, eps=1e-6)
        ids = candidates(q, keys, pos, diagnostics)
        scores = (8 * (q.unsqueeze(2) * gather(keys, ids)).sum(-1)).masked_fill(ids < 0, -1e9)
        return ids[:, :, :2], ids, scores


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d, h = c.d_model, c.kv_heads * c.dh
        self.pre, self.mid = RMS(d), RMS(d)
        self.qkv = linear(d, d + 2 * h)
        self.out = linear(d, d)
        self.gate_up = linear(d, 2 * c.ffn)
        self.down = linear(c.ffn, d)
        self.gamma = nn.Parameter(torch.zeros(c.n_heads, c.dh))

    def forward(self, x, rot, bank=None, past=None, offset=0):
        c = self.c
        b, s, t, d = x.shape
        h = c.kv_heads * c.dh
        q, k, v = self.qkv(self.pre(x)).split([d, h, h], dim=-1)
        q, k, v = [a.reshape(b, s, t, -1, c.dh).transpose(2, 3) for a in (q, k, v)]
        q, k = rope_rms(q, rot), rope_rms(k, rot)
        log_c = 0.5 + 3 * torch.tanh(
            (q.float() * self.gamma[None, None, :, None, :]).sum(-1, keepdim=True) / math.sqrt(c.dh)
        )
        if bank is None:
            per = state_of(k, v)
            run = per.cumsum(1) if past is None else torch.cat((past, per), 1).cumsum(1)
            state = preceding(run) if past is None else run[:, :-1]
            carry = run[:, -1:].clone()
            bg = (offset + torch.arange(s, device=x.device) * 32)[None, :]
            count = torch.full_like(bg, 32)
            valid = None
        else:
            state, pk, pv, ok, bg = bank
            count = ok.sum(-1) + 32
            k, v = torch.cat((pk, k), 3), torch.cat((pv, v), 3)
            valid = F.pad(ok, (0, t), value=True)
        if c.adjusted:
            log_c = adjust(log_c, bg, count)
        y, mass = read_partition(q, state, k, v, valid, log_c, bg > 0)
        x = x + self.out(y.transpose(2, 3).reshape(b, s, t, d))
        g, u = self.gate_up(self.mid(x)).chunk(2, -1)
        x = x + self.down(F.silu(g) * u)
        if bank is None:
            return x, carry
        # Detached anchor for teacher labels only.
        return (
            x,
            (q.detach(), k[:, :, :, -t:].detach(), v[:, :, :, -t:].detach(), log_c.detach()),
            mass,
        )


@torch.no_grad()
def gain_labels(anchor, old, recent_k, recent_v, recent_ok, pk, pv, ids, *, teacher="greedy"):
    """Detached shortlist teacher. Scores are computed only during training/eval.
    Take one head per GQA group and four slots of the final denoising layer.
    The optional exact-pair mode minimizes this sampled error over all valid
    pairs of shortlist positions. It never changes the live attention read.
    """
    q, k, v, log_c = anchor
    with fp32(q):
        groups = q.shape[2] // pk.shape[2]
        q = q[:, :, ::groups, ::8].float()
        scale = log_c[:, :, ::groups, ::8].exp()
        qr = phi(q)
        r = torch.cat((recent_k, k), dim=3).float()
        rv = torch.cat((recent_v, v), dim=3)
        active = F.pad(recent_ok, (0, k.size(3)), value=True)
        # With head RMS normalization, |logit| <= sqrt(d) up to BF16 rounding.
        a = ((q @ r.transpose(-1, -2)) / math.sqrt(q.size(-1))).exp()
        base = scale * (qr @ old) + (a * active[:, :, None, None, :]) @ append_one(rv)
        keys = gather(pk, ids).transpose(2, 3).float()
        vals = gather(pv, ids).transpose(2, 3)
        exact = ((q.unsqueeze(3) @ keys.transpose(-1, -2)) / math.sqrt(q.size(-1))).exp()
        approx = scale.unsqueeze(3) * (qr.unsqueeze(3) @ phi(keys).transpose(-1, -2))
        change = ((exact - approx) @ append_one(vals)) * (ids >= 0)[:, :, None, :, None, None]

        def mean(z):
            return z[..., :-1] / z[..., -1:].clamp_min(1e-12)

        target = mean(base + change.sum(3)).unsqueeze(3)

        def error(z):
            return (mean(z) - target).square().mean((2, 4, 5))

        available = ids >= 0
        if teacher == "exact-pair":
            # With K=16 there are 120 possible unordered pairs. Tile across
            # pairs so that the temporary read is no larger than K candidates.
            # argmin breaks ties in lexicographic order of shortlist indices.
            n = ids.size(-1)
            if n < 2:
                return ids.new_zeros((*ids.shape[:-1], 2))
            pairs = torch.triu_indices(n, n, offset=1, device=ids.device)
            losses = []
            for left, right in pairs.split(n, dim=1):
                both = available.index_select(-1, left) & available.index_select(-1, right)
                z = base.unsqueeze(3) + change.index_select(3, left) + change.index_select(3, right)
                losses.append(error(z).masked_fill(~both, torch.inf))
            winner = torch.cat(losses, dim=-1).argmin(-1)
            # A block with <3 candidates has zero auxiliary loss. The chosen
            # dummy indices are in bounds even when all scores were masked.
            return pairs.T[winner]
        if teacher != "greedy":
            raise ValueError("teacher must be greedy or exact-pair")
        best = error(base.unsqueeze(3) + change).masked_fill(~available, torch.inf).argmin(-1)
        chosen = torch.arange(ids.size(-1), device=ids.device) == best[..., None]
        base1 = base + (change * chosen[:, :, None, :, None, None]).sum(3)
        second = (
            error(base1.unsqueeze(3) + change)
            .masked_fill(~available | chosen, torch.inf)
            .argmin(-1)
        )
        return torch.stack((best, second), -1)


def router_loss(logits, ids, teachers):
    enough = (ids >= 0).sum(-1) >= 3
    nll = -F.log_softmax(logits.float(), -1).gather(-1, teachers).mean(-1)
    # Normalize per independent stream, then take the equal-row mean. This
    # commutes with equal-size DDP and accumulation splits even if the number
    # of eligible blocks differs between rows.
    return ((nll * enough).sum(-1) / enough.sum(-1).clamp_min(1)).mean()


class LaLaLanD(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.cfg = c
        d, h = c.d_model, c.kv_heads * c.dh
        self.table = nn.Embedding(c.vocab_size, c.embed_width)
        self.projection = linear(c.embed_width, d)
        self.slot = nn.Parameter(torch.empty(c.block_size, d))
        self.bos = nn.Parameter(torch.empty(d))
        self.time = nn.Embedding(c.steps, d)
        self.encoder = nn.ModuleList(Layer(c) for _ in range(c.encoder_layers))
        self.enc_norm = RMS(d)
        self.write_kv = linear(d, 2 * h)
        self.query, self.plan_out = linear(d, d), linear(d, d)
        self.router = Router(c)
        from dataclasses import replace

        self.body = nn.ModuleList(
            Layer(replace(c, ffn=c.body_ffn)) for _ in range(c.denoiser_layers)
        )
        self.final = RMS(d)
        self.apply(self._init)
        nn.init.normal_(self.slot, std=0.02)
        nn.init.normal_(self.bos, std=0.02)
        for stack, repeats in ((self.encoder, 1), (self.body, c.loops)):
            for layer in stack:
                for proj in (layer.out, layer.down):
                    nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * len(stack) * repeats))

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)

    def owners(self):
        low = (self.table, self.projection, self.time, self.body, self.final)
        ids = {id(p) for m in low for p in m.parameters()}
        return {
            owner: sum(p.numel() for p in self.parameters() if (id(p) in ids) == (owner == "L"))
            for owner in ("H", "L")
        }

    def embed(self, ids):
        return self.projection(self.table(ids))

    def rotation(self, x, offset=0):
        c = self.cfg
        with fp32(x):
            p = offset + torch.arange(x.shape[1] * x.shape[2], device=x.device, dtype=torch.float32)
            w = c.rope_base ** (
                -torch.arange(0, c.dh, 2, device=x.device, dtype=torch.float32) / c.dh
            )
            theta = (p[:, None] * w).view(1, x.shape[1], 1, x.shape[2], -1)
            return theta.cos(), theta.sin()

    def prepare(
        self,
        blocks,
        rot,
        ck=False,
        training_labels=True,
        past=None,
        commit_only=False,
        diagnostics=None,
        keep_encoder=0,
    ):
        """All live inputs for block b are exclusive of its clean content."""
        b, s, t = blocks.shape
        c, d = self.cfg, self.cfg.d_model
        x = self.embed(blocks)
        enc = []
        if past is not None:
            prev, last, prior, all_state, keys, values, route = past
            offset = keys.size(1)
        else:
            prev = [None] * len(self.encoder)
            offset = 0
            last = self.bos.view(1, 1, d).expand(b, 1, d)
        for layer, cache in zip(self.encoder, prev, strict=True):
            args = (x, rot, None, cache, offset * 16)
            x, next_state = (
                checkpoint(layer, *args, use_reentrant=False, preserve_rng_state=False)
                if ck and len(enc) >= keep_encoder
                else layer(*args)
            )
            enc.append(next_state)
        x = self.enc_norm(x)
        k, v = (
            self.write_kv(x)
            .reshape(b, s, t, 2, c.kv_heads, c.dh)
            .permute(3, 0, 1, 4, 2, 5)
            .unbind(0)
        )
        pk, pv = pages(rope_rms(k, rot)), pages(v)
        # The cumulative state at m is the sum of pages [0,m). Holding the
        # newest page aside avoids a high-mass subtraction on every block.
        per = state_of(pk, pv)
        means = x.unflatten(2, (2, 16)).mean(3).flatten(1, 2)
        rkeys = F.normalize(self.router.k(means).float(), dim=-1, eps=1e-6)
        if past is None:
            all_state = torch.zeros_like(per[:, :1])
            prior = all_state
        else:
            pk, pv, rkeys = [
                torch.cat((a, z), 1) for a, z in ((keys, pk), (values, pv), (route, rkeys))
            ]
        acc = torch.cat((all_state, per), 1).cumsum(1)
        pos = offset + torch.arange(0, 2 * s, 2, device=x.device)
        full = acc[:, :-1:2]
        old = torch.cat((prior, acc[:, 1:-2:2]), 1)
        end = torch.cat((last, x[:, :-1, -1]), 1)
        carry = (
            tuple(enc),
            x[:, -1:, -1].clone(),
            acc[:, -2:-1].clone(),
            acc[:, -1:].clone(),
            pk,
            pv,
            rkeys,
        )
        if commit_only:
            return carry
        seed = end.unsqueeze(2) + self.slot
        q = self.query(F.rms_norm(seed.float(), (d,), eps=1.0e-6))
        q = rope_rms(q.view(b, s, t, c.n_heads, c.dh).transpose(2, 3), rot)
        with fp32(q):
            raw = phi(gq(q, c.kv_heads)) @ full
            read = raw[..., :-1] / raw[..., -1:].clamp_min(1.0e-12)
            read = read.reshape_as(q).transpose(2, 3).reshape(b, s, t, d)
        plan = seed + self.plan_out(read)
        chosen, ids, scores = self.router(plan, rkeys, pos, diagnostics)
        recent = (pos - 1).view(1, s, 1).expand(b, -1, -1)
        rid = torch.cat((recent, chosen), -1)
        valid = valid_tokens(rid, c.page_size)
        rk, rv = page_read(pk, rid), page_read(pv, rid)
        bg = (pos[None, :] - (rid >= 0).sum(-1)) * 16
        remaining = bg > 0
        drop = state_of(
            rk[:, :, :, c.page_size :], rv[:, :, :, c.page_size :], valid[:, :, c.page_size :]
        )
        state = torch.where(remaining[:, :, None, None, None], old - drop, 0.0)
        bank = (state, rk, rv, valid, bg)
        aux = None
        if training_labels:
            aux = (
                scores,
                ids,
                old.detach(),
                rk[:, :, :, : c.page_size].detach(),
                rv[:, :, :, : c.page_size].detach(),
                valid[:, :, : c.page_size],
                pk.detach(),
                pv.detach(),
            )
        return plan, bank, chosen, aux, carry

    def denoise(self, noisy, t, rot, plan, bank, ck=False):
        x = self.embed(noisy) + plan + self.time(t - 1).unsqueeze(2)
        for _ in range(self.cfg.loops):
            for layer in self.body:
                if ck:
                    x, anchor, mass = checkpoint(layer, x, rot, bank, use_reentrant=False)
                else:
                    x, anchor, mass = layer(x, rot, bank)
        return self.final(x), anchor, mass

    def logits(self, h):
        reduced = F.linear(h, self.projection.weight.T)
        return F.linear(reduced, self.table.weight[: self.cfg.text_vocab]).float()

    def _ce(self, h, y):
        return F.cross_entropy(self.logits(h), y, reduction="none")

    def segment_loss(self, ids, mask, t, weight, past, offset, ck):
        blocks = ids.view(len(ids), -1, 32)
        rot = self.rotation(blocks, offset)
        plan, bank, chosen, aux, carry = self.prepare(blocks, rot, ck, True, past)
        h, anchor, mass = self.denoise(
            blocks.masked_fill(mask, self.cfg.mask_id), t, rot, plan, bank, ck
        )
        scores, cands, *args = aux
        labels = gain_labels(anchor, *args, cands)
        usable = (cands >= 0).sum(-1) >= 3
        route = (-F.log_softmax(scores, -1).gather(-1, labels).mean(-1) * usable).sum()
        active = weight > 0
        features, targets, weights = h[active], blocks[active], weight[active]
        cost = h.sum() * 0.0
        for a in range(0, len(features), self.cfg.ce_chunk):
            sl = slice(a, a + self.cfg.ce_chunk)
            ce = (
                checkpoint(self._ce, features[sl], targets[sl], use_reentrant=False)
                if ck
                else self._ce(features[sl], targets[sl])
            )
            cost = cost + (ce * weights[sl]).sum()
        return torch.stack((cost, route, usable.sum().float(), mass * t.numel())), carry

    def packed_loss(self, ids, mask, t, weight, policy):
        """A single 16K graph per device. Preserve each row's original denominator."""
        keep, chunk, limit = policy
        b, n = ids.shape
        if n > 16384 or n > self.cfg.max_seq or n % 32:
            raise ValueError("use streamed path above 16K")
        blocks = ids.view(b, -1, 32)
        rot = self.rotation(blocks)
        plan, bank, _, aux, _ = self.prepare(blocks, rot, True, True, keep_encoder=keep)
        h, anchor, mass = self.denoise(
            blocks.masked_fill(mask, self.cfg.mask_id), t, rot, plan, bank, True
        )
        scores, cands, *args = aux
        labels = gain_labels(anchor, *args, cands)
        valid = (cands >= 0).sum(-1) >= 3
        nll = -F.log_softmax(scores, -1).gather(-1, labels).mean(-1)
        route = (nll * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        idx = weight.flatten().nonzero().flatten()
        features = h.flatten(0, 2).index_select(0, idx)
        targets = blocks.flatten().index_select(0, idx)
        loss = []
        for f, y in zip(features.split(chunk), targets.split(chunk), strict=True):
            # Retain log probabilities only while there is room for the backward workspaces.
            if limit and (
                not ids.is_cuda or torch.cuda.memory_allocated(ids.device) < limit * 2**30
            ):
                loss.append(self._ce(f, y))
            else:
                loss.append(
                    checkpoint(self._ce, f, y, use_reentrant=False, preserve_rng_state=False)
                )
        values = torch.cat(loss)
        cost = values.new_zeros(b * n).scatter(0, idx, values).view_as(weight)
        return (cost * weight).sum((1, 2)), route, mass

    def forward(self, ids, mask, t, weight, segment=4096, group=16, ck=True, policy=None):
        if policy is not None:
            return self.packed_loss(ids, mask, t, weight, policy)
        # One loss denominator per logical row. Carry every differentiable tensor.
        n = ids.size(1)
        if n % 32 or not 0 < n <= self.cfg.max_seq or segment % 32 or segment <= 0 or group < 1:
            raise ValueError("invalid stream length")

        def replay(start, end, past):
            part = 0
            for i in range(start, end, segment):
                j = min(i + segment, end)
                sl = slice(i // 32, j // 32)
                args = (ids[:, i:j], mask[:, sl], t[:, sl], weight[:, sl], past, i, ck)
                z, past = (
                    checkpoint(self.segment_loss, *args, use_reentrant=False)
                    if ck
                    else self.segment_loss(*args)
                )
                part = part + z
            return part, past

        total = 0
        state = None
        for i in range(0, n, segment * group):
            args = (i, min(n, i + segment * group), state)
            z, state = (
                checkpoint(replay, *args, use_reentrant=False)
                if ck and n > segment * group
                else replay(*args)
            )
            total = total + z
        loss, route, valid, mass = total.unbind()
        return loss, route / valid.clamp_min(1), mass / t.numel()

    @torch.no_grad()
    def commit(self, ids, state=None):
        offset = state[4].size(1) * 16 if state is not None else 0
        if (
            ids.size(1) % 32
            or ids.size(1) < 32
            or offset + ids.size(1) > self.cfg.max_seq
            or (ids < 0).any()
            or (ids >= self.cfg.text_vocab).any()
        ):
            raise ValueError("commit clean aligned text only")
        for piece in ids.split(4096, 1):
            b = piece.view(len(ids), -1, 32)
            rot = self.rotation(b, offset)
            state = self.prepare(b, rot, False, False, state, True)
            offset += piece.size(1)
        return state

    @torch.no_grad()
    def predict(self, state, greedy=True, seed=42, generate=True, diagnostics=None):
        # A dummy block is excluded from the bank by the exclusive prefix scan.
        batch = state[1].size(0) if state is not None else 1
        offset = state[4].size(1) * 16 if state is not None else 0
        if offset + 32 > self.cfg.max_seq:
            raise ValueError("no space for block")
        dev = self.bos.device
        y = torch.full((batch, 1, 32), self.cfg.mask_id, dtype=torch.long, device=dev)
        rot = self.rotation(y, offset)
        plan, bank, pages, _, _ = self.prepare(y, rot, False, False, state, diagnostics=diagnostics)
        g = torch.Generator(device=dev).manual_seed(seed)
        for step in range(4, 0, -1):
            t = y.new_full((batch, 1), step)
            h, _, mass = self.denoise(y, t, rot, plan, bank)
            if step == 4:
                first = self.logits(h[:, 0, 0])
                if not generate:
                    return first, None, pages[:, 0], mass
            reveal = (y == self.cfg.mask_id) & (
                torch.rand(y.shape, generator=g, device=dev) < 1 / step
            )
            z = self.logits(h[reveal])
            if len(z):
                y[reveal] = (
                    z.argmax(-1)
                    if greedy
                    else torch.multinomial(z.softmax(-1), 1, generator=g).flatten()
                )
        return first, y[:, 0], pages[:, 0], mass


def corruption(ids, answers, seed, steps=4):
    """Generate one deterministic corruption from a global stream ID."""
    b, n = ids.shape
    g = torch.Generator(device=ids.device).manual_seed(seed)
    t = torch.randint(1, steps + 1, (b, n // 32), device=ids.device, generator=g)
    a = answers.view(b, -1, 32)
    t = t.masked_fill(a.any(-1), steps)
    mask = torch.rand(a.shape, device=ids.device, generator=g) < t.unsqueeze(-1) / steps
    linked = a.any((1, 2))[:, None, None]
    weight = torch.where(linked, a.float(), mask.float() * (steps / t.float()).unsqueeze(-1))
    return mask, t, weight
