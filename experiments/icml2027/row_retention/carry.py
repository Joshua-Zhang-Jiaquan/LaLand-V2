"""Observe native fake segment histories without adding any dispatched operators."""

from math import prod
from types import SimpleNamespace

import torch

from architecture import Model, ModelConfig
from architecture.archive import Pages
from architecture.network import Carry
from confirmation_training.binding import bind
from selective_replay.meta import _fake, _lookup as _lexical_lookup


_INDEX = (1, 2**19, 3)


def _widths(tokens, segment):
    """Equal-size appends leave one chunk per set bit, largest first."""
    n = tokens // segment
    return tuple(segment // 16 << k for k in reversed(range(n.bit_length())) if n & (1 << k))


def _pages(archive, widths, dtype, tail):
    if not (
        type(archive) is Pages
        and type(archive.start) is int
        and archive.start == 0
        and type(archive.chunks) is tuple
        and len(archive.chunks) == len(widths)
        and all(_fake(x, dtype, (1, w, *tail)) for x, w in zip(archive.chunks, widths))
    ):
        raise ValueError(f"expected a complete fake page archive with widths {widths}")
    return sum(prod(x.shape) for x in archive.chunks)


class Inspection:
    """One complete row, including the reverse segment visits on backward.

    The callback stores only integers. Within one prepare it checks the prior
    index and the returned raw archive and postings by identity. Checkpoint
    restoration can rewrap tensor objects, so only forward handoffs require
    the same objects between calls.
    """

    def __init__(self, cfg, segment, segments):
        if not (
            type(cfg) is ModelConfig
            and type(segment) is type(segments) is int
            and (cfg.text_vocab, segment) in ((96, 64), (248070, 4096))
            and segments in (1, 4, 16)
            and segment * segments <= cfg.max_seq
            and cfg.retrieval == "lexical"
            and cfg.archive == "device"
            and cfg.memory == "additive"
            and cfg.correction == "surviving"
            and cfg.refinement == "deterministic"
            and cfg.location == "local"
            and cfg.copy_dim == 64
            and cfg.rounds == 2
            and (cfg.decoder, cfg.hierarchy) in (("ar", False), ("diffusion", True))
        ):
            raise ValueError("unexpected row configuration")
        self.cfg, self.segment = cfg, segment
        self._offsets = list(range(0, segment * segments, segment))
        self._forward, self._backward, self._chunks = [], [], []
        self._replay = False
        self._previous = self._pending = self._returned = None
        native = bind(Model.prepare, lexical=SimpleNamespace(lookup=self._lookup))

        # A plain function can be installed on a private Model subclass.
        def prepare(
            model,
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
            if not (
                model.cfg == cfg
                and model.training
                and ck is True
                and training_labels is True
                and streamed is True
                and commit_only is False
                and read_only is False
                and diagnostics is None
                and teacher is None
                and prepared_latent is None
                and _fake(blocks, torch.long, (1, segment // 32, 32))
            ):
                raise ValueError("expected one checkpointed fake segment")
            offset = self._begin(past)
            result = native(
                model,
                blocks,
                rot,
                ck,
                training_labels,
                past,
                keep_encoder=keep_encoder,
                seeds=seeds,
                streamed=streamed,
            )
            self._complete(offset, result)
            return result

        self.prepare = prepare

    def _state(self, carry, tokens):
        cfg = self.cfg
        state = (1, 1, cfg.kv_heads, 2 * cfg.dh, cfg.dh + 1)
        if not (
            type(carry) is Carry
            and type(carry.encoder) is tuple
            and len(carry.encoder) == (cfg.encoder_layers if cfg.hierarchy else 0)
            and all(
                _fake(x, torch.float32, state) for x in (*carry.encoder, carry.prior, carry.full)
            )
            and _fake(carry.last, torch.bfloat16, (1, 1, cfg.d_model))
            and _fake(carry.index, torch.int32, _INDEX)
            and carry.history is carry.delay is carry.latent is carry.proposals is None
        ):
            raise ValueError(f"inconsistent fake additive carry at {tokens} tokens")
        widths = _widths(tokens, self.segment)
        kv = sum(
            _pages(p, widths, torch.bfloat16, (cfg.kv_heads, 16, cfg.dh))
            for p in (carry.keys, carry.values)
        )
        raw = _pages(carry.copy_ids, widths, torch.int32, (16,))
        _pages(carry.route, widths, torch.bfloat16, (0,))
        leaves = (
            *carry.encoder,
            carry.prior,
            carry.full,
            carry.last,
            carry.index,
            *carry.keys.chunks,
            *carry.values.chunks,
            *carry.copy_ids.chunks,
            *carry.route.chunks,
        )
        return tuple(map(id, leaves)), (2 * kv, 4 * raw, 4 * prod(carry.index.shape))

    def _begin(self, past):
        order = self._offsets[::-1] if self._replay else self._offsets
        seen = self._backward if self._replay else self._forward
        if self._pending is not None or len(seen) >= len(order):
            raise ValueError(f"overlapping or excess segment visit after {seen}")
        offset = order[len(seen)]
        if offset == 0:
            if past is not None:
                raise ValueError("fresh segment received a prior")
            prior = None
        else:
            identity, _ = self._state(past, offset)
            if not self._replay and identity != self._previous:
                raise ValueError("forward segment replaced the previous carry")
            prior = id(past.index)
        self._pending = (offset, prior)
        return offset

    @torch.no_grad()
    def _lookup(self, new, pos, offset, prior, ids, batch, *, skip, diagnostics, text_vocab):
        if type(offset) is not int:
            raise ValueError("expected an integer page offset")
        tokens = 16 * offset
        blocks = self.segment // 32
        if not (
            self._pending == (tokens, None if prior is None else id(prior))
            and self._returned is None
            and batch == 1
            and skip is False
            and diagnostics is None
            and text_vocab == self.cfg.text_vocab
            and _fake(new, torch.int32, (1, blocks * 2, 16))
            and _fake(pos, torch.long, (blocks,))
        ):
            raise ValueError(f"unexpected lexical invocation at {tokens} tokens")
        _pages(ids, _widths(tokens + self.segment, self.segment), torch.int32, (16,))
        visits = self._backward if self._replay else self._forward
        visits.append(tokens)
        ranked, index = _lexical_lookup(new, pos, offset, prior, ids, batch, text_vocab=text_vocab)
        if not (
            _fake(ranked, torch.long, (1, blocks, 62))
            and _fake(index, torch.int32, _INDEX)
            and index is not prior
        ):
            raise ValueError("unexpected lexical metadata result")
        self._returned = (id(index), id(ids))
        return ranked, index

    def _complete(self, offset, result):
        _, _, chosen, aux, carry = result
        identity, sizes = self._state(carry, offset + self.segment)
        if not (
            self._returned == (id(carry.index), id(carry.copy_ids))
            and _fake(chosen, torch.long, (1, self.segment // 32, 2))
            and _fake(aux.ids, torch.long, (1, self.segment // 32, 16))
            and aux.keys is carry.keys
            and aux.values is carry.values
            and aux.route is carry.route
        ):
            raise ValueError("lexical result or archive changed in prepare")
        if not self._replay:
            self._previous, self._sizes = identity, sizes
            self._chunks.append([int(x.shape[1]) for x in carry.keys.chunks])
        self._pending = self._returned = None

    def finish_forward(self):
        if self._replay or self._pending is not None or self._forward != self._offsets:
            raise ValueError(f"incomplete or repeated forward with offsets {self._forward}")
        self._previous = None
        self._replay = True

    def report(self):
        if not self._replay or self._pending is not None or self._backward != self._offsets[::-1]:
            raise ValueError(f"incomplete reverse visits with offsets {self._backward}")
        kv, raw, index = self._sizes
        return dict(
            forward=list(self._forward),
            backward=list(self._backward),
            kv_bytes=kv,
            raw_bytes=raw,
            index_bytes=index,
            forward_chunks=[list(x) for x in self._chunks],
        )
