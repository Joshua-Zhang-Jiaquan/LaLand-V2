"""LaLanD-Muir v2. Only commit() changes the persistent stream."""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .memory import History, Probes, Router, geometry, unit
from .muir import Backbone, Muir, linear, norm

VARIANTS = ("baseline", "sparse", "iterative", "mlp", "no_history", "full")


@dataclass
class Stream:
    cache: list | None = None
    last: Tensor | None = None
    history: History = field(default_factory=History)

    def detach(self):
        self.cache = [(s.detach(), t.detach()) for s, t in self.cache]
        self.last = self.last.detach()
        self.history.detach()


@dataclass
class Condition:
    last: Tensor
    dictionary: Tensor
    basis: Tensor
    selected: Tensor | None
    scores: Tensor | None


def cosine(time):
    a = time[:, None, None] * math.pi / 2
    return a.cos(), a.sin()


class Denoiser(nn.Module):
    def __init__(self, c, mlp):
        super().__init__()
        s = c["denoiser"]
        d = s["width"]
        z = s["sample_width"]
        self.input = linear(z, d)
        self.dictionary = linear(c["reader"]["readout_width"] * z, d)
        self.feature = linear(c["backbone"]["width"], d)
        self.time = linear(s["timestep_features"], d)
        self.position = nn.Parameter(torch.randn(s["sequence"], d) * 0.02)
        self.mlp = mlp
        if mlp:
            self.layers = nn.ModuleList(
                nn.Sequential(norm(d), linear(d, 6 * d), nn.GELU(), linear(6 * d, d))
                for _ in range(s["layers"])
            )
        else:
            self.layers = nn.ModuleList(Muir(s) for _ in range(s["layers"]))
        self.output = nn.Sequential(norm(d), linear(d, z))

    def context(self, cond):
        return self.feature(cond.last) + self.dictionary(cond.dictionary.flatten(1))

    def forward(self, z, t, ctx):
        freq = torch.linspace(0, math.log(10000), self.time.in_features // 2, device=z.device).exp()
        angle = t[:, None] * freq
        h = self.time(torch.cat((angle.sin(), angle.cos()), -1)) + ctx
        x = self.input(z) + h[:, None] + self.position
        for i, layer in enumerate(self.layers):
            if self.mlp:
                x = x + layer(x)
            elif i % 2:
                x = layer(x.flip(1))[0].flip(1)
            else:
                x = layer(x)[0]
        return self.output(x).float()


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        s = c["decoder"]
        d = s["width"]
        self.bridge = linear(c["backbone"]["width"], d)
        self.slot = linear(s["slot_input_width"], d)
        self.pos = nn.Parameter(torch.randn(s["tokens"], d) * 0.02)
        self.layers = nn.ModuleList(Muir(s) for _ in range(s["layers"]))
        self.norm = norm(d)

    def forward(self, last, reads):
        x = self.slot(reads) + self.bridge(last)[:, None] + self.pos
        for layer in self.layers:
            x = layer(x)[0]
        return self.norm(x) @ self.bridge.weight


class LaLand(nn.Module):
    def __init__(self, c, variant="full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.config = c
        self.variant = variant
        self.backbone = Backbone(c)
        self.probes = Probes(c["reader"])
        self.router = Router(c)
        self.denoiser = Denoiser(c, variant == "mlp")
        self.decoder = Decoder(c)

    def logits(self, x):
        return F.linear(x, self.backbone.embed.weight).float()

    def commit(self, ids, stream, history=True):
        features, stream.cache, q, r = self.backbone(ids, stream.cache)
        stream.last = features[:, -1].to(stream.cache[0][1].dtype, copy=True)
        if history and self.variant not in ("baseline", "no_history"):
            self.router.commit(stream.history, r, self.probes.P)
        return features, q, r

    def prefill(self, ids, stream=None, chunk=256):
        stream = stream or Stream()
        for part in ids.split(chunk, 1):
            self.commit(part, stream)
        return stream

    def condition(self, stream, mode="full", oracle=None):
        b = self.backbone
        gain = b.layers[b.tap].gamma.view(b.layers[b.tap].heads, -1)[b.indices]
        probes = self.probes(stream.cache[b.tap][0][:, b.indices], gain)
        mem, selected, scores = self.router(stream.history, stream.last, mode, oracle)
        d = unit(torch.cat((probes.mT, mem), 1)).mT.contiguous()
        return Condition(stream.last, d, geometry(d), selected, scores)

    def target(self, cond, future_reads):
        with torch.no_grad(), torch.autocast(future_reads.device.type, enabled=False):
            f = F.linear(future_reads.float(), self.probes.P)
            return (f @ cond.basis) / self.probes.scale

    def decode(self, cond, z):
        with torch.autocast(z.device.type, enabled=False):
            reads = (z * self.probes.scale) @ cond.basis.mT
        return self.decoder(cond.last, reads)

    def sample(self, cond, steps=4, noise=None):
        if steps < 1:
            raise ValueError("positive evaluation count required")
        b = cond.last.size(0)
        shape = (b, self.config["decoder"]["tokens"], cond.dictionary.size(-1))
        if self.variant == "sparse":
            # One fixed read per slot, cycling through the retrieved read bank.
            slots = cond.dictionary.mT[:, self.config["reader"]["prefix_probes"] :]
            return self.decoder(
                cond.last, slots[:, torch.arange(shape[1], device=slots.device) % slots.size(1)]
            )
        ctx = self.denoiser.context(cond)
        if self.variant == "iterative":
            z = torch.zeros(shape, device=ctx.device)
        else:
            z = noise if noise is not None else torch.randn(shape, device=ctx.device)
        for i in range(steps, 0, -1):
            t = torch.full((b,), i / steps, device=z.device)
            v = self.denoiser(z, t, ctx)
            if self.variant == "iterative":
                z = z + v / steps
            else:
                # DDIM in v coordinates, using the cosine angle difference.
                angle = math.pi / (2 * steps)
                z = math.cos(angle) * z - math.sin(angle) * v
        return self.decode(cond, z)

    @torch.no_grad()
    def generate(
        self,
        stream,
        length,
        steps=4,
        temperature=0.0,
        eos=None,
        mode="full",
        oracle=None,
        on_block=None,
    ):
        if eos is not None and stream.last.size(0) != 1:
            raise ValueError("Use independent streams for variable EOS lengths")
        chunks = []
        while length > 0:
            if self.variant == "baseline":
                features = stream.last[:, None]
            else:
                cond = self.condition(stream, mode, oracle)
                oracle = None
                features = self.sample(cond, steps)
            logits = self.logits(features[:, :length])
            if temperature:
                ids = torch.multinomial((logits / temperature).softmax(-1).flatten(0, 1), 1).view(
                    logits.shape[:2]
                )
            else:
                ids = logits.argmax(-1)
            stop = False
            if eos is not None:
                hits = torch.where(ids[0] == eos)[0]
                if hits.numel():
                    ids = ids[:, : hits[0].item() + 1]
                    stop = True
            if on_block:
                on_block(ids)
            self.commit(ids, stream)
            chunks.append(ids)
            length -= ids.size(1)
            if stop:
                break
        return torch.cat(chunks, 1)
