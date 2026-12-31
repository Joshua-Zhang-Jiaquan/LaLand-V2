"""A local CE index substitution with native segment arithmetic and reductions."""

from dataclasses import replace

import torch
from torch.utils.checkpoint import checkpoint

from architecture import routing, vocabulary
from cycle_four import model
from cycle_three import model as previous
import stream_c4
from stream_cast.candidate import require

from . import _Selection


class _Indexed(previous.Model):
    def _segment(
        self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy
    ):
        if not isinstance(weight, _Selection):
            return super()._segment(
                ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy
            )
        weight, idx, start = weight
        require(
            len(ids) == 1
            and start == offset
            and policy is None
            and self.cfg.decoder == "ar"
            and idx.device == ids.device == weight.device
            and idx.dtype == torch.long,
            "expected the indexed streamed AR segment",
        )
        # Keep the native segment body verbatim except for the index source.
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
        noisy = (
            blocks
            if self.cfg.decoder == "ar"
            else blocks.masked_fill(mask, self.cfg.mask_id)
        )
        keep_body = 0 if self.cfg.hierarchy else min(keep, self.cfg.encoder_layers)
        h, anchor, mass = self.denoise(
            noisy, t, rot, plan, bank, ck, keep_body, streamed
        )
        losses = routing.losses(self.cfg, anchor, aux, evidence)
        features = h.flatten(0, 2).index_select(0, idx)
        targets = blocks.flatten().index_select(0, idx)
        cache = None
        if policy is not None and len(features) > chunk:
            cache = vocabulary.cache(self.table.weight[: self.cfg.text_vocab])
        costs = []
        for f, y in zip(features.split(chunk), targets.split(chunk), strict=True):
            if not ck or (
                limit
                and (
                    not ids.is_cuda
                    or torch.cuda.memory_allocated(ids.device) < limit * 2**30
                )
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


class _Cast(stream_c4.Cast, _Indexed):
    pass


class _Retain(stream_c4.Retain, _Indexed):
    pass


class _Both(stream_c4.Both, _Indexed):
    pass


_CLASSES = {"native": _Indexed, "cast": _Cast, "retain": _Retain, "both": _Both}


def make(arm, mode="native", size="tiny", *, ce_chunk=None):
    """Match stream_c4.make initialization, parameter names and row_scope."""
    require(mode in _CLASSES and arm in model.ARMS, "unsupported reader")
    cfg = model.preset(arm, size)
    if ce_chunk is not None:
        require(size == "tiny" and ce_chunk == 13, "tiny CE stress fixture only")
        cfg = replace(cfg, ce_chunk=ce_chunk)
    net = _CLASSES[mode](cfg)
    if isinstance(cfg, model.ResidualConfig):
        net.refiner = model.ResidualReader(net.refiner)
    return net.float()
