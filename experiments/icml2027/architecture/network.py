"""ICML pilot implementing one prefix-only retrieval for every 32-token block."""

from dataclasses import replace
from typing import NamedTuple

import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.checkpoint import checkpoint

import model as block
from . import archive, decoder, lexical, memory, routing, vocabulary
from .config import ModelConfig
from .copy_read import CopyHead
from .refinement import Refinement


class Carry(NamedTuple):
    encoder: tuple
    last: torch.Tensor
    prior: torch.Tensor
    full: torch.Tensor
    keys: archive.Pages
    values: archive.Pages
    route: archive.Pages
    history: object
    index: object
    delay: object
    latent: object
    proposals: object = None
    copy_ids: object = None


def stream_checkpoint(fn, *args):
    """Expose nested carry tensors to the outer checkpoint's saved-tensor hooks.

    Capturing a Python Carry or Pages tuple in the argument closure would keep
    every merged archive reachable. Only the shape specification is captured.
    """
    leaves, spec = tree_flatten(args)

    def restore(*items):
        return fn(*tree_unflatten(items, spec))

    return checkpoint(restore, *leaves, use_reentrant=False, preserve_rng_state=False)


def _encode(net, blocks, rot, past, offset, ck, keep, streamed=False):
    x = net.embed(blocks)
    enc = []
    for layer, cache in zip(net.encoder, past, strict=True):
        args = (x, rot, None, cache, offset)
        if not ck or len(enc) < keep:
            x, carry = layer(*args)
        elif streamed:
            x, carry = stream_checkpoint(layer, *args)
        else:
            x, carry = checkpoint(layer, *args, use_reentrant=False, preserve_rng_state=False)
        enc.append(carry)
    return net.enc_norm(x), tuple(enc)


@torch.no_grad()
def extract_teacher(teacher, ids):
    """Detached frozen H targets, never made available to the live decoder."""
    if teacher.training:
        raise ValueError("use an eval-mode teacher")
    if ids.size(1) % 32 or not 0 < ids.size(1) <= teacher.cfg.max_seq:
        raise ValueError("teacher needs clean aligned rows")
    past = [None] * len(teacher.encoder)
    targets = []
    for offset in range(0, ids.size(1), 4096):
        blocks = ids[:, offset : offset + 4096].reshape(len(ids), -1, 32)
        x, past = _encode(teacher, blocks, teacher.rotation(blocks, offset), past, offset, False, 0)
        targets.append(x.flatten(1, 2).detach())
    return torch.cat(targets, 1)


class Model(block.LaLaLanD):
    def __init__(self, c):
        super().__init__(c)
        if not c.hierarchy:
            # Preserve the layer multiset and parameter count, collapse the H stack.
            self.body = torch.nn.ModuleList([*self.encoder, *self.body])
            self.encoder = torch.nn.ModuleList()
        if c.decoder == "ar":
            self.time.requires_grad_(False)
        if c.retrieval in ("recent", "none") or c.supervision == "none":
            self.router.requires_grad_(False)
        self.gates = memory.PageGates(c)
        if c.retrieval == "indexed":
            planes = archive.projections(c.router_dim, c.index_seed, self.bos.device)
            self.register_buffer("hash_planes", planes, persistent=False)
        self.refiner = None if c.refinement == "none" else Refinement(c)
        if self.refiner is not None:
            self.refiner.apply(self._init)
        self.copy_head = CopyHead(c) if c.copy_dim else None

    def owners(self):
        if not self.cfg.hierarchy:
            return {"H": 0, "L": sum(p.numel() for p in self.parameters())}
        return super().owners()

    def _pages(self, blocks, rot, past, ck, keep, offload, streamed):
        c = self.cfg
        b, s, t = blocks.shape
        offset = past.keys.size(1) if past is not None else 0
        prev = past.encoder if past is not None else [None] * len(self.encoder)
        x, enc = _encode(self, blocks, rot, prev, offset * 16, ck, keep, streamed)
        k, v = (
            self.write_kv(x)
            .reshape(b, s, t, 2, c.kv_heads, c.dh)
            .permute(3, 0, 1, 4, 2, 5)
            .unbind(0)
        )
        pk, pv = block.pages(block.rope_rms(k, rot)), block.pages(v)
        means = x.unflatten(2, (2, 16)).mean(3).flatten(1, 2)
        # Fixed lexical routing needs no learned projections or page embeddings.
        rkeys = (
            x.new_empty(b, 2 * s, 0)
            if c.retrieval == "lexical"
            else F.normalize(self.router.k(means).float(), dim=-1, eps=1e-6)
        )
        forget, write = self.gates(means)
        width = c.resident_pages if c.correction == "evicted" else None
        # Reuse the exact clean-key feature map for packed gain labels. Never
        # retain an expanded page-feature archive across streaming segments.
        with block.fp32(pk):
            features = block.phi(pk)
            per = features.transpose(-1, -2) @ block.append_one(pv)
        scan = memory.scan(per, forget, write, past, width, offload)
        for_labels = features.detach() if past is None and not offload else None

        def append(existing, value):
            return archive.Pages.append(existing, value.cpu() if offload else value)

        keys = append(None if past is None else past.keys, pk)
        values = append(None if past is None else past.values, pv)
        route = archive.Pages.append(None if past is None else past.route, rkeys)
        return x, enc, scan, keys, values, route, rkeys, for_labels

    def _read_only(self, blocks, past):
        """Single-block query without speculative memory or index writes."""
        c = self.cfg
        b, s, t = blocks.shape
        if s != 1:
            raise ValueError("read_only accepts one block")
        x = self.bos.new_zeros(b, s, t, c.d_model)
        evicted = None
        if past is None:
            enc = ()
            pk = x.new_zeros(b, 1, c.kv_heads, 16, c.dh)
            keys = values = archive.Pages((pk,))
            route = archive.Pages((x.new_zeros(b, 1, c.router_dim),))
            prior = full = x.new_zeros(b, 1, c.kv_heads, 2 * c.dh, c.dh + 1, dtype=torch.float32)
            history = delay = None
            if c.correction == "evicted":
                w = c.resident_pages
                queue = full.expand(-1, w, -1, -1, -1)
                suffix = full[..., :1].unsqueeze(-1).expand(-1, -1, -1, -1, -1, w)
                evicted = (full, queue, suffix)
        else:
            enc = past.encoder
            keys, values, route = past.keys, past.values, past.route
            prior, full = past.prior, past.full
            history, delay = past.history, past.delay
            if delay is not None:
                start, queue, decay = delay
                suffix = decay.movedim(1, -1).unsqueeze(1).flip(-1).cumprod(-1).flip(-1)
                evicted = (start * suffix[..., 0], queue, suffix)
        at_read = None if history is None else history[0]
        scan = memory.Scan(full, prior, prior, full, history, at_read, delay, evicted)
        return x, enc, scan, keys, values, route, None, None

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
        seeds=None,
        teacher=None,
        prepared_latent=None,
        read_only=False,
        streamed=False,
    ):
        c = self.cfg
        b, s, t = blocks.shape
        d = c.d_model
        offload = c.archive == "host"
        if offload and torch.is_grad_enabled():
            raise ValueError("host staging is an inference-only option")
        if read_only and (training_labels or commit_only):
            raise ValueError("read_only is for prediction only")
        offset = 0 if past is None else past.keys.size(1)
        last = self.bos.view(1, 1, d).expand(b, 1, d) if past is None else past.last
        pos = offset + torch.arange(0, 2 * s, 2, device=blocks.device)
        x, enc, scan, keys, values, route, rkeys, for_labels = (
            self._read_only(blocks, past)
            if read_only
            else self._pages(blocks, rot, past, ck, keep_encoder, offload, streamed)
        )
        index = None if past is None else past.index
        prior_latent = None if past is None else past.latent
        latent = proposals = None
        if c.correction == "evicted":

            def trim(pages):
                return pages.tail(c.resident_pages)

            history = None if scan.history is None else (scan.history[0], trim(scan.history[1]))
            kept = trim(keys), trim(values), trim(route)
        else:
            history = scan.history
            kept = keys, values, route

        copy_ids = kept_ids = page_ids = None
        if self.copy_head is not None or c.retrieval == "lexical":
            copy_ids = None if past is None else past.copy_ids
            if past is not None and copy_ids is None:
                raise ValueError("raw ID archive requires prefill with the same model")
            if not read_only:
                page_ids = blocks.reshape(b, 2 * s, 16).to(torch.int32)
                copy_ids = archive.Pages.append(copy_ids, page_ids.cpu() if offload else page_ids)
            kept_ids = (
                copy_ids.tail(c.resident_pages)
                if c.correction == "evicted" and copy_ids is not None
                else copy_ids
            )

        def carry():
            return Carry(
                enc,
                x[:, -1:, -1].clone(),
                scan.prior,
                scan.final,
                *kept,
                history,
                index,
                scan.delay,
                latent,
                proposals if read_only else None,
                kept_ids,
            )

        skip = commit_only and (c.location == "local" or prepared_latent is not None)
        if not skip:
            end = torch.cat((last, x[:, :-1, -1]), 1)
            seed = end.unsqueeze(2) + self.slot
            query = self.query(F.rms_norm(seed.float(), (d,), eps=1e-6))
            query = block.rope_rms(query.view(b, s, t, c.n_heads, c.dh).transpose(2, 3), rot)
            no_linear = diagnostics is not None and diagnostics.get("no_linear", False)
            with block.fp32(query):
                raw = block.phi(block.gq(query, c.kv_heads)) @ scan.full
                context = raw[..., :-1] / raw[..., -1:].clamp_min(1e-12)
                context = context.reshape_as(query).transpose(2, 3).reshape(b, s, t, d)
            plan = seed + self.plan_out(torch.zeros_like(context) if no_linear else context)
            q = (
                plan.new_empty((b, s, 0), dtype=torch.float32)
                if c.retrieval == "lexical"
                else F.normalize(self.router.q(plan.mean(2)).float(), dim=-1, eps=1e-6)
            )
        indexed = None
        if c.retrieval == "indexed":
            codes = None if skip else archive.hashes(q, self.hash_planes)
            if read_only:
                indexed = archive.query_index(codes, pos, index)
            else:
                new = archive.hashes(rkeys, self.hash_planes)
                indexed, index = archive.lookup(new, codes, pos, offset, index)
        elif c.retrieval == "lexical":
            indexed, index = lexical.lookup(
                page_ids,
                pos,
                offset,
                index,
                copy_ids,
                b,
                skip=skip,
                diagnostics=diagnostics,
                text_vocab=c.text_vocab,
            )
        if skip:
            if prepared_latent is not None:
                _, latent = self.refiner.advance(prior_latent, x, prepared_latent)
            return carry()
        chosen, ids = routing.select(c, q, route, pos, indexed, diagnostics)
        no_sparse = c.retrieval == "none" or (
            diagnostics is not None and diagnostics.get("no_sparse", False)
        )
        state, rk, rv, valid, bg = memory.partition(
            scan, pos, chosen, keys, values, c.correction, no_sparse
        )
        if no_linear:
            state, bg = torch.zeros_like(state), torch.zeros_like(bg)
        shuffle = diagnostics is not None and diagnostics.get("shuffle", False)
        address_values = rv
        if shuffle:
            # Perturb values only after excluding the actual selected writes.
            rv = rv.unflatten(3, (3, 16)).roll(7, 4).flatten(3, 4)
        bank = (state, rk, rv, valid, bg)
        state_cost = x.new_zeros(b, dtype=torch.float32)
        if self.refiner is not None:
            rounds = None if diagnostics is None else diagnostics.get("rounds")
            plan, latent, proposals, state_cost = self.refiner(
                plan, bank, x, prior_latent, seeds, offset // 2, teacher, rounds
            )
        if commit_only:
            return carry()
        if self.copy_head is not None and not (diagnostics and diagnostics.get("no_copy")):
            read = self.copy_head.prepare(copy_ids, chosen, address_values, valid, shuffle)
            bank = (*bank, read)
        aux = None
        if training_labels:
            aux = routing.RouteLabels(
                q,
                route,
                ids,
                pos,
                scan.old.detach(),
                rk[:, :, :, :16].detach(),
                rv[:, :, :, :16].detach(),
                valid[:, :, :16],
                keys,
                values,
                scan.history,
                scan.log_at_read,
                state_cost,
                for_labels,
            )
        return plan, bank, chosen, aux, carry()

    def score_slots(self, h, bank, selection, *, copy=True):
        """Select by boolean [B,S,32] mask, integer slot or (row, block, slot)."""
        if type(selection) is int:
            selection = (slice(None), slice(None), selection)
        logits = self.logits(h[selection])
        if not copy or self.copy_head is None or len(bank) == 5:
            return logits
        return self.copy_head.combine(logits, h, bank[5], selection)

    def denoise(self, noisy, t, rot, plan, bank, ck=False, keep_body=0, streamed=False):
        if self.copy_head is not None:
            bank = bank[:5]
        if self.cfg.decoder == "ar":
            return decoder.ar_denoise(
                self, noisy, rot, plan, bank, ck, keep_body, stream_checkpoint if streamed else None
            )
        if not ck or (not keep_body and not streamed):
            return super().denoise(noisy, t, rot, plan, bank, ck)
        # Without a separate H stack, the former encoder layers are at the
        # front of the decoder. Apply the retention policy there instead.
        x = self.embed(noisy) + plan + self.time(t - 1).unsqueeze(2)
        for i, layer in enumerate(self.body):
            if i < keep_body:
                x, anchor, mass = layer(x, rot, bank)
            elif streamed:
                x, anchor, mass = stream_checkpoint(layer, x, rot, bank)
            else:
                x, anchor, mass = checkpoint(
                    layer, x, rot, bank, use_reentrant=False, preserve_rng_state=False
                )
        return self.final(x), anchor, mass

    def _ce(self, h, y, cache=None):
        if cache is None:
            return super()._ce(h, y)
        reduced = F.linear(h, self.projection.weight.T)
        logits = F.linear(reduced, vocabulary.view(cache)).float()
        return F.cross_entropy(logits, y, reduction="none")

    @torch.no_grad()
    def commit(self, ids, state=None, seeds=None, diagnostics=None):
        offset = state.keys.size(1) * 16 if state is not None else 0
        if (
            ids.size(1) % 32
            or ids.size(1) < 32
            or offset + ids.size(1) > self.cfg.max_seq
            or (ids < 0).any()
            or (ids >= self.cfg.text_vocab).any()
        ):
            raise ValueError("commit clean aligned text only")
        for piece in ids.split(4096, 1):
            blocks = piece.reshape(len(ids), -1, 32)
            rot = self.rotation(blocks, offset)
            state = self.prepare(blocks, rot, False, False, state, True, diagnostics, seeds=seeds)
            offset += piece.size(1)
        return state

    predict = decoder.predict

    def _segment(self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy):
        b, n = ids.shape
        keep, chunk, limit = policy if policy is not None else (0, self.cfg.ce_chunk, 0)
        blocks = ids.reshape(b, -1, 32)
        rot = self.rotation(blocks, offset)
        streamed = ck and policy is None
        plan, bank, _, aux, carry = self.prepare(
            blocks,
            rot,
            ck,
            True,
            past,
            keep_encoder=keep,
            seeds=seeds,
            teacher=teacher,
            streamed=streamed,
        )
        noisy = blocks if self.cfg.decoder == "ar" else blocks.masked_fill(mask, self.cfg.mask_id)
        keep_body = 0 if self.cfg.hierarchy else min(keep, self.cfg.encoder_layers)
        h, anchor, mass = self.denoise(noisy, t, rot, plan, bank, ck, keep_body, streamed)
        losses = routing.losses(self.cfg, anchor, aux, evidence)
        idx = weight.flatten().nonzero().flatten()
        features = h.flatten(0, 2).index_select(0, idx)
        targets = blocks.flatten().index_select(0, idx)
        cache = None
        if policy is not None and len(features) > chunk:
            cache = vocabulary.cache(self.table.weight[: self.cfg.text_vocab])
        costs = []
        for f, y in zip(features.split(chunk), targets.split(chunk), strict=True):
            if not ck or (
                limit
                and (not ids.is_cuda or torch.cuda.memory_allocated(ids.device) < limit * 2**30)
            ):
                ce = self._ce(f, y, cache)
            else:
                ce = checkpoint(
                    self._ce, f, y, cache, use_reentrant=False, preserve_rng_state=False
                )
            costs.append(ce)
        cost = (
            h.new_zeros(b * n, dtype=torch.float32)
            .scatter(0, idx, torch.cat(costs))
            .view_as(weight)
        )
        if self.copy_head is not None:
            cost = self.copy_head.loss(h, bank[5], blocks, cost)
        cost = (cost * weight).sum((1, 2))
        z = torch.stack((cost, *losses, mass.expand(b) * n, aux.state_cost * n))
        return z, carry

    def forward(
        self,
        ids,
        mask,
        t,
        weight,
        segment=4096,
        group=16,
        ck=True,
        policy=None,
        evidence=None,
        teacher=None,
        seeds=None,
    ):
        """Per-stream sufficient statistics. Objective normalization belongs to the trainer."""
        b, n = ids.shape
        c = self.cfg
        shape = (b, n // 32, 32)
        if n % 32 or not 0 < n <= c.max_seq or segment % 32 or segment <= 0 or group < 1:
            raise ValueError("invalid stream length")
        if mask.shape != shape or weight.shape != shape or t.shape != shape[:2]:
            raise ValueError("expected block-aligned mask, t, and weight")
        if evidence is not None and (
            evidence.shape != (b, n // 32, 2) or evidence.dtype != torch.long
        ):
            raise ValueError("evidence must be absolute long page IDs [batch,blocks,2]")
        if teacher is not None:
            if c.refinement != "diffusion" or teacher.shape != (b, n, c.teacher_dim or c.d_model):
                raise ValueError("invalid teacher for latent denoising")
            teacher = teacher.detach().reshape(b, n // 32, 32, -1)
        elif self.training and c.refinement == "diffusion":
            raise ValueError("latent diffusion training requires a frozen teacher")
        if policy is not None:
            if n > 16384 or len(policy) != 3 or policy[1] <= 0:
                raise ValueError("packed policy requires <=16K and positive CE chunk")
            segment = n

        def replay(start, end, past):
            part = 0
            for i in range(start, end, segment):
                j = min(i + segment, end)
                sl = slice(i // 32, j // 32)
                args = (
                    ids[:, i:j],
                    mask[:, sl],
                    t[:, sl],
                    weight[:, sl],
                    past,
                    i,
                    ck,
                    None if evidence is None else evidence[:, sl],
                    None if teacher is None else teacher[:, sl],
                    seeds,
                    policy,
                )
                z, past = (
                    stream_checkpoint(self._segment, *args)
                    if ck and policy is None
                    else self._segment(*args)
                )
                part = part + z
            return part, past

        total = 0
        state = None
        for i in range(0, n, segment * group):
            args = (i, min(n, i + segment * group), state)
            z, state = (
                stream_checkpoint(replay, *args) if ck and n > segment * group else replay(*args)
            )
            total = total + z
        loss, gain, usable, target, positive, mass, state_loss = total.unbind()
        route = gain / usable.clamp_min(1) + target / positive.clamp_min(1)
        return loss, route, mass.mean() / n, state_loss / n


def build_model(cfg):
    if isinstance(cfg, dict):
        cfg = ModelConfig(**cfg)
    if not isinstance(cfg, ModelConfig):
        raise TypeError("build_model expects a ModelConfig or its dictionary representation")
    return Model(cfg)


def load_without_copy(cfg, weights):
    """Strictly load the underlying language model for paired copy-off rescoring."""
    if isinstance(cfg, dict):
        cfg = ModelConfig(**cfg)
    with torch.random.fork_rng(devices=[]):
        model = build_model(replace(cfg, copy_dim=0))
    model.load_state_dict(
        {k: v for k, v in weights.items() if not k.startswith("copy_head.")}, strict=True
    )
    return model.eval()
