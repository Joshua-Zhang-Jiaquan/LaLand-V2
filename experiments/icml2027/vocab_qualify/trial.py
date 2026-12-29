"""Synthetic score matrices, tied vocabulary projection and the actual copy head."""

import torch
from torch import nn
from torch.nn import functional as F

import architecture
import model as block
from architecture.archive import Pages
from architecture.copy_read import CopyHead
from vocab_probe.buffered import buffered_ce, chunks
from . import protocol as p


class Rejected(Exception):
    """A numerical failure, independent of any measured speed."""


def compare(reference, observed, reason):
    if reference.keys() != observed.keys():
        raise Rejected("shape")
    counts = {}
    for name, tensors in reference.items():
        counts[name] = 0
        for x, y in zip(tensors, observed[name], strict=True):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise Rejected("shape")
            if not torch.isfinite(x).all().item() or not torch.isfinite(y).all().item():
                raise Rejected("nonfinite")
            integer = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[x.dtype]
            if not torch.equal(x.view(integer), y.view(integer)):
                raise Rejected(reason)
            counts[name] += x.numel()
    return counts


def signed(n, device):
    # Includes exact zeros, negative and positive derivatives.
    return ((torch.arange(n, device=device) * 7 + 3) % 17 - 8).float() / 8


class Scores:
    def __init__(self, rank, n, device, vocab):
        g = torch.Generator(device=device).manual_seed(p.seed(rank, n))
        scores = torch.randn(n, vocab, device=device, dtype=torch.bfloat16, generator=g)
        targets = torch.randint(vocab, (n,), generator=g, device=device)

        def pattern(i):
            return slice((i - rank) % 8, None, 8)

        scores[pattern(0)].fill_(2.0)
        scores[pattern(1), :3] = 64.0
        scores[pattern(2)].mul_(256.0)
        scores[pattern(3)].fill_(-768.0)
        scores[pattern(3), -1] = 768.0
        scores[pattern(4), 0] = 18.0
        scores[pattern(4), 1] = 17.875
        # Repeated IDs, ignored padding, endpoint IDs and tie winners.
        for j, target in enumerate((0, 1, 7, vocab - 1, 0, 7, -100, 7)):
            targets[pattern(j)] = target
        self.x = scores.requires_grad_()
        self.y = targets
        self.dy = signed(n, device)

    def run(self, mode, tile, keep):
        if mode == "original":
            losses = F.cross_entropy(self.x.float(), self.y, reduction="none")
        else:
            losses = buffered_ce(self.x, self.y, tile, mode)
        (dx,) = torch.autograd.grad(losses, self.x, self.dy)
        return dict(loss=(losses.detach(),), bf16_score_grad=(dx,))


class Head(architecture.Model):
    """Construct just the tied projection, embedding and pointer of the released model."""

    def __init__(self, cfg):
        nn.Module.__init__(self)
        self.cfg = cfg
        self.table = nn.Embedding(cfg.vocab_size, cfg.embed_width)
        self.projection = block.linear(cfg.embed_width, cfg.d_model)
        self.apply(self._init)
        self.copy_head = CopyHead(cfg)
        self.native_calls = [0, 0]

    def _ce(self, h, y, cache=None):
        self.native_calls[0] += 1
        self.native_calls[1] += len(y)
        return super()._ce(h, y, cache)


def make_head(device, *, small=False):
    cfg = architecture.preset(
        "tiny" if small else "200m",
        copy_dim=64,
        retrieval="lexical",
        supervision="none",
        ce_chunk=32 if small else p.CHUNK,
    )
    if not small:
        p.check(
            (cfg.vocab_size, cfg.text_vocab, cfg.embed_width, cfg.d_model, cfg.kv_heads, cfg.dh)
            == (248320, p.VOCAB, 256, 640, 2, 64),
            "unexpected head",
        )
    # Do not instantiate the transformer or load a checkpoint.
    torch.manual_seed(517917)
    with torch.device(device):
        return Head(cfg)


class Work:
    def __init__(self, model, rank, n, device):
        self.model, self.n, self.device = model, n, device
        cfg = model.cfg
        g = torch.Generator(device=device).manual_seed(p.seed(rank, n))
        blocks = (n + 31) // 32
        shape = (1, blocks, 32)
        y = torch.randint(8, cfg.text_vocab, shape, generator=g, device=device)
        y[:, :, :2] = 7
        y[:, :, 2::4] = cfg.text_vocab - 1
        self.targets = y
        self.tokens = y.clone()
        self.tokens[:, :, 3::5] = cfg.mask_id
        self.weights = signed(n, device)
        pages = torch.zeros(1, 2, 16, dtype=torch.int32, device=device)
        pages[:, 1] = 1
        pages[:, :, :3] = 7
        self.pages = Pages((pages,))
        chosen = torch.tensor([(0, 1), (0, -1), (-1, -1)], dtype=torch.long, device=device)
        self.chosen = chosen[(torch.arange(blocks, device=device) + rank) % 3][None]
        last = torch.zeros(1, blocks, 1, dtype=torch.long, device=device)
        self.valid = (torch.cat((last, self.chosen), -1) >= 0).repeat_interleave(16, -1)
        self.values = torch.randn(
            1, blocks, cfg.kv_heads, 48, cfg.dh, device=device, generator=g, requires_grad=True
        )
        self.noise = torch.randn(
            *shape, cfg.d_model, dtype=torch.bfloat16, device=device, generator=g
        )
        # Confirm actual duplicate-hit, valid-but-missing and inactive support counts.
        ids = self.pages.fetch(self.chosen).flatten(2)
        valid = self.valid[:, :, 16:]
        counts = ((ids.unsqueeze(2) == y.unsqueeze(-1)) & valid.unsqueeze(2)).sum(-1).flatten()[:n]
        active = valid.any(-1).repeat_interleave(32, -1).flatten()[:n]
        self.support = [
            (counts >= 2).sum().item(),
            (active & (counts == 0)).sum().item(),
            (~active).sum().item(),
        ]
        p.check(self.support == p.pointer_counts(n, rank), "pointer coverage changed")

    def run(self, mode, tile, keep):
        model = self.model
        c = model.cfg
        n = self.n
        model.native_calls = [0, 0]
        with torch.autocast(self.device.type, dtype=torch.bfloat16, cache_enabled=False):
            h = model.embed(self.tokens) + self.noise
            read = model.copy_head.prepare(self.pages, self.chosen, self.values, self.valid, False)
            ce = chunks(
                model,
                h.flatten(0, 2)[:n],
                self.targets.flatten()[:n],
                chunk=c.ce_chunk,
                retained_chunks=keep,
                mode=mode,
                tile=tile,
            )
            nll = F.pad(ce, (0, self.targets.numel() - n)).view_as(self.targets)
            values = model.copy_head.loss(h, read, self.targets, nll).flatten()[:n]
            total = (values * self.weights).sum()
        params = (
            h,
            model.table.weight,
            model.projection.weight,
            self.values,
            *model.copy_head.parameters(),
        )
        dh, dt, dp, dv, *copy = torch.autograd.grad(total, params)
        p.check(
            model.native_calls == p.calls(n, keep, original=mode == "original", chunk=c.ce_chunk),
            "wrong checkpoint replay count",
        )
        return dict(
            loss=(ce.detach(), values.detach(), total.detach().view(1)),
            hidden=(dh,),
            table=(dt,),
            projection=(dp,),
            values=(dv,),
            copy=tuple(copy),
        )


def safety(work, mode, b, c, tiles=p.TILES):
    # Native repeat is a gate of its own. Never time a numerically unstable baseline.
    base = work.run("original", tiles[0], b)
    size = compare(base, work.run("original", tiles[0], b), "native_drift")
    for name, values in base.items():
        dtype = torch.bfloat16 if name in ("hidden", "bf16_score_grad") else torch.float32
        if any(x.dtype != dtype for x in values):
            raise Rejected("shape")
    if isinstance(work, Work) and min(work.support) > 0:
        # Matching rows must actually exercise the key, query and gate paths.
        if not all(torch.count_nonzero(x).item() for x in (*base["values"], *base["copy"])):
            raise Rejected("inactive_copy")
    for tile in tiles:
        if compare(base, work.run(mode, tile, c), "candidate_drift") != size:
            raise Rejected("shape")
    return dict(
        counts=size,
        pointer=getattr(work, "support", None),
        comparisons=1 + len(tiles),
        bit_mismatches=0,
        nonfinite=0,
    )


def cpu_smoke(mode):
    p.check(mode in ("native", "anchor"), "CPU smoke covers unfused paths only")
    device = torch.device("cpu")
    model = make_head(device, small=True)
    cases = []
    for n in (1, 31, 32, 33, 67):
        for work in (Scores(n % 8, n, device, model.cfg.text_vocab), Work(model, n % 8, n, device)):
            cases.append(safety(work, mode, 1, 2, tiles=(8, 16, 32)))
    return dict(
        device="cpu",
        mode=mode,
        cases=len(cases),
        elements=sum(sum(x["counts"].values()) * x["comparisons"] for x in cases),
        cpu_equal=True,
        h100_qualified=False,
    )
