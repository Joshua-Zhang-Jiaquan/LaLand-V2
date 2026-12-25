"""An early/late causal token stack and a slower, separately owned planner."""

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .hl_config import VARIANTS, ownership, seed, spec, validate
from .hl_memory import Archive
from .hl_stream import Stream
from .muir import Muir, linear, norm


def text_scores(scores, text_vocab):
    """Check only assigned text rows. The physical padding deliberately contains -inf."""
    if not 0 < text_vocab <= scores.size(-1):
        raise ValueError("Invalid eligible text vocabulary")
    eligible = scores[..., :text_vocab]
    if not bool(torch.isfinite(eligible).all()):
        raise ValueError("Nonfinite eligible text logits")
    return eligible


def stack(c, key, n):
    layers = nn.ModuleList(Muir(spec(c, key)) for _ in range(n))
    for layer in layers:
        layer.scan_group = c.get("scan_group", 1)
        layer.scan_tile = c.get("scan_tile", 32)
    return layers


def retained_layers(budget_mib, batch, length, width, depth):
    # FP32 autograd storage estimate from the pilot's 32-row Muir scan.
    # ~0.762 MiB/position at width 768 and ~1.016 MiB at 1024.
    # Use a margin and include padded positions. Do not reserve unused memory.
    cost_kib = 820 if width == 768 else 1100
    return min(depth, budget_mib * 1024 // (batch * length * cost_kib))


def run(layers, x, past, save, retain=0):
    caches = []
    for j, layer in enumerate(layers):
        args = (x, past[j] if past else None)
        if layer.training and torch.is_grad_enabled() and j < len(layers) - retain:
            x, cache, _ = checkpoint(layer, *args, use_reentrant=False)
        else:
            x, cache, _ = layer(*args)
        if save:
            caches.append(cache)
    return x, tuple(caches)


class Low(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, n, _ = c["low"]
        self.embed = nn.Embedding(c["vocab"], d)
        self.text_vocab = c.get("text_vocab", c["vocab"])
        nn.init.normal_(self.embed.weight, std=0.02)
        self.early = stack(c, "low", c["split"])
        self.late = stack(c, "low", n - c["split"])
        self.final = norm(d)

    def forward(self, ids, past=None, *, stream=False):
        early, late = past if past else ((), ())
        x, early = run(self.early, self.embedding(ids), early, stream)
        x, late = run(self.late, x, late, stream)
        output = self.final(x)
        return (output, (early, late)) if stream else output

    @property
    def text_weight(self):
        if self.text_vocab == self.embed.num_embeddings:
            return self.embed.weight
        return self.embed.weight[: self.text_vocab]

    def embedding(self, ids):
        # Restrict inputs as well as outputs without remapping any stored IDs.
        return F.embedding(ids, self.text_weight)

    def logits(self, hidden):
        logits = F.linear(hidden, self.text_weight)
        padding = self.embed.num_embeddings - self.text_vocab
        return F.pad(logits, (0, padding), value=-math.inf) if padding else logits


class Refiner(nn.Module):
    def __init__(self, c):
        super().__init__()
        r = c["ref"][0]
        self.rounds = c["rounds"]
        self.inp = linear(c["plan"], r)
        self.time = linear(2, r)
        self.slot = nn.Parameter(torch.randn(c["stride"], r) * 0.02)
        self.fwd, self.rev = stack(c, "ref", 2)
        self.norm = norm(r)
        self.out = linear(r, c["plan"])

    def core(self, u):
        # Only the latent slots interact bidirectionally. No real token enters this scan.
        u = F.rms_norm(u, (u.size(-1),), eps=1e-6)
        return (self.fwd(u)[0] + self.rev(u.flip(1))[0].flip(1)) * 0.5

    def velocity(self, z, ctx, t, h=0, fast=0):
        angle = t * math.pi / 2
        te = self.time(torch.stack((angle.cos(), angle.sin()), -1))
        e = self.inp(z) + ctx[:, None] + te[:, None] + self.slot
        fast = self.core(e + h + fast)
        h = self.core(h + fast)
        return self.out(self.norm(h)), h, fast

    def forward(self, ctx, z, diffusion):
        h = fast = 0
        angle = math.pi / (2 * self.rounds)
        for i in range(self.rounds):
            t = z.new_full((len(z),), 1 - i / self.rounds)
            v, h, fast = self.velocity(z, ctx, t, h, fast)
            z = z * math.cos(angle) - v * math.sin(angle) if diffusion else z + v / self.rounds
        return z


class High(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, w, r = c["low"][0], c["high"][0], c["ref"][0]
        self.bridge = linear(d, w)
        self.archive = Archive(c)
        self.layers = stack(c, "high", c["high"][1])
        self.final = norm(w)
        self.direct = linear(w, c["plan"])
        self.context = linear(w, r)
        self.refiner = Refiner(c)
        self.feedback = linear(c["plan"], d)
        self.gate = nn.Parameter(torch.tensor([0.05]))

    def observe(self, mid, s, save, history=True, retain_mib=0):
        obs = self.bridge(mid).float()
        if s.history and history:
            obs = obs + self.archive(mid, s)
        retain = retained_layers(retain_mib, *obs.shape, len(self.layers))
        x, s.high = run(self.layers, obs, s.high, save, retain)
        return self.final(x)


def noise(state, count, width, device, tag="plan"):
    # Counter identity is independent of batch order, padding and prefill chunk boundaries.
    k = state.stride
    if device.type == "meta":
        return torch.empty(len(state.documents) * count, k, width, device=device)
    rows = []
    for key, offset in zip(state.documents, state.offsets):
        for i in range(count):
            g = torch.Generator(device="cpu").manual_seed(
                seed(tag, state.seed, key, offset + (state.anchors + i) * k, state.draw)
            )
            rows.append(torch.randn(k, width, generator=g))
    return torch.stack(rows).to(device)


class Pair(nn.Module):
    def __init__(self, c, variant="iterative", history=True):
        super().__init__()
        validate(c)
        if variant not in VARIANTS:
            raise ValueError("Invalid variant")
        self.config = c
        self.variant = variant
        self.history = history and variant != "low"
        self.low = Low(c)
        self.high = High(c)
        ownership(self)
        self.high.requires_grad_(variant != "low")
        self.high.archive.requires_grad_(self.history)
        for mod in (self.high.refiner, self.high.context):
            mod.requires_grad_(variant in ("iterative", "diffusion"))
        self.gate_scale = 1.0

    def initial(self, batch, documents=None, offsets=None, seed=0, draw=0):
        docs = tuple(range(batch)) if documents is None else tuple(documents)
        starts = (0,) * batch if offsets is None else tuple(offsets)
        if len(docs) != batch or len(starts) != batch or any(t < 0 for t in starts):
            raise ValueError("Invalid stream identities")
        return Stream(docs, starts, self.variant, self.history, self.config["stride"], seed, draw)

    def hidden(self, ids, state, save=True, control=None):
        c = self.config
        s = replace(state, selected=None)
        if (
            ids.ndim != 2
            or not ids.size(1)
            or len(s.documents) != len(ids)
            or (s.variant, s.history, s.stride) != (self.variant, self.history, c["stride"])
        ):
            raise ValueError("Incompatible stream")
        b, n = ids.shape
        budget = c.get("activation_gib", 0) * 1024 if self.training and torch.is_grad_enabled() else 0
        high_budget = budget // 4 if self.variant != "low" else 0
        # Cache the last layers first, so backward frees them before earlier replay.
        retain = retained_layers(budget - high_budget, b, n, *c["low"][:2])
        late = min(len(self.low.late), retain)
        mid, s.early = run(self.low.early, self.low.embedding(ids), s.early, save, retain - late)
        x = mid
        ctx = plan = None
        if self.variant != "low":
            k = s.stride
            start = (-s.position) % k
            guides = [s.guide[:, s.slot :]] if s.slot else []
            if n > start:
                features = self.high.observe(
                    mid[:, start::k], s, save, control != "no_history", high_budget
                )
                a = features.size(1)
                plan = self.high.direct(features).unsqueeze(2).expand(-1, -1, k, -1)
                ctx = self.high.context(features)
                if self.variant != "slow":
                    diffusion = self.variant == "diffusion"
                    z = (
                        noise(s, a, c["plan"], ids.device)
                        if diffusion
                        else mid.new_zeros(b * a, k, c["plan"])
                    )
                    ref = self.high.refiner
                    args = (ctx.flatten(0, 1), z, diffusion)
                    residual = (
                        checkpoint(ref, *args, use_reentrant=False)
                        if self.training and torch.is_grad_enabled()
                        else ref(*args)
                    )
                    plan = plan + residual.reshape_as(plan)
                if control == "shuffle":
                    plan = plan.roll(1, 2)
                guide = self.high.feedback(plan) * self.high.gate.tanh() * self.gate_scale
                guides.append(guide.flatten(1, 2))
                s.guide = guide[:, -1].clone()
                s.anchors += a
            if control != "zero_gate":
                x = mid + torch.cat(guides, 1)[:, :n]
        x, s.late = run(self.low.late, x, s.late, save, late)
        s.position += n
        if not s.slot:
            s.guide = None
        return self.low.final(x), s, ctx, plan

    def forward_hidden(self, ids, **kwargs):
        return self.hidden(ids, self.initial(len(ids), **kwargs), False)[0]

    def forward(self, ids, **kwargs):
        return self.low.logits(self.forward_hidden(ids, **kwargs))

    def prefill(self, ids, state=None, **kwargs):
        if state is not None and kwargs:
            raise ValueError("Reset to change the stream identity")
        h, s, _, _ = self.hidden(ids, state or self.initial(len(ids), **kwargs))
        return self.low.logits(h), s

    def step(self, ids, state):
        if ids.ndim == 1:
            ids = ids[:, None]
        if ids.size(1) != 1:
            raise ValueError("step accepts exactly one token")
        return self.prefill(ids, state)

    @torch.inference_mode()
    def choice_logits(self, prompts, names):
        # Right padding is outside every read position. Discard all state after scoring.
        device = self.low.embed.weight.device
        rows = [torch.as_tensor(x, device=device, dtype=torch.long) for x in prompts]
        ids = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        lengths = torch.tensor(list(map(len, prompts)), device=device)
        s = self.initial(len(rows), names, seed=seed("eval"))
        last = self.low.embed.weight.new_zeros(len(rows), self.config["low"][0])
        for j in range(0, ids.size(1), 256):
            h, s, _, _ = self.hidden(ids[:, j : j + 256], s)
            idx = (lengths - 1 - j).clamp(0, h.size(1) - 1)
            last = torch.where(
                (lengths > j)[:, None], h[torch.arange(len(rows), device=device), idx], last
            )
        return self.low.logits(last)

    @torch.inference_mode()
    def generate(self, prompts, limit=32, eos=None, documents=None, **kwargs):
        if limit < 0:
            raise ValueError("Invalid generation length")
        outputs = [[] for _ in prompts]
        groups = {}
        for i, prompt in enumerate(prompts):
            if not len(prompt):
                raise ValueError("Empty prompt")
            groups.setdefault(len(prompt), []).append(i)
        device = self.low.embed.weight.device
        for length, indices in groups.items():
            batch = torch.stack(
                [torch.as_tensor(prompts[i], device=device, dtype=torch.long) for i in indices]
            )
            docs = [documents[i] if documents is not None else i for i in indices]
            s = self.initial(len(batch), documents=docs, **kwargs)
            for j in range(0, length, 256):
                h, s, _, _ = self.hidden(batch[:, j : j + 256], s)
            for step in range(limit):
                y = text_scores(self.low.logits(h[:, -1]), self.low.text_vocab).argmax(-1)
                keep = []
                for j, idx in enumerate(indices):
                    token = y[j].item()
                    outputs[idx].append(token)
                    if token != eos:
                        keep.append(j)
                if not keep or step + 1 == limit:
                    break
                indices = [indices[j] for j in keep]
                h, s, _, _ = self.hidden(y[keep, None], s.select(keep))
        return outputs
