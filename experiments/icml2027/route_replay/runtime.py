"""Row-scoped treatment for the streamed synthetic rehearsal.

The original model, decoder, K/V cache, copy head and losses are unchanged.
Only the lexical dependency of a private copy of prepare is replaced.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from architecture import lexical, network
from confirmation_training.binding import bind
from .plan import BLOCK, require, shortlists


@dataclass
class Counts:
    builds: int = 0
    forward: int = 0
    replay: int = 0
    bytes: int = 0
    backward: int = 0


class _Row:
    def __init__(self, model):
        self.counts = Counts()
        self.cfg = model.cfg
        self.source = self.ranks = self.ce_hook = None
        self.done = self.ce_seen = False
        self.used = set()

    def build(self, ids, segment):
        require(
            self.source is None and type(segment) is int and segment > 0 and segment % BLOCK == 0,
            "one aligned training forward per scope",
        )
        self.ranks = shortlists(ids, text_vocab=self.cfg.text_vocab)
        self.source = ids
        self.version = ids._version
        self.segment = segment
        self.counts.builds += 1
        self.counts.bytes = self.ranks.untyped_storage().nbytes()

    def check(self):
        require(
            self.source is not None and self.source._version == self.version,
            "clean row missing or changed",
        )

    def loss_grad(self, grad):
        self.check()
        require(
            self.done and not self.ce_seen and grad.dtype == torch.float32,
            "expected one loss backward",
        )
        self.ce_seen = True

    def accumulated(self, grad):
        self.check()
        require(
            self.done and self.ce_seen and not self.counts.backward and grad.dtype == torch.float32,
            "unexpected master gradient",
        )
        self.counts.backward += 1

    @torch.no_grad()
    def lookup(self, new, pos, offset, prior, ids, batch, *, skip, diagnostics, text_vocab):
        self.check()
        start = offset * lexical.PAGE
        blocks = pos.numel()
        end = start + blocks * BLOCK
        require(
            prior is None
            and diagnostics is None
            and not skip
            and batch == 1
            and text_vocab == self.cfg.text_vocab
            and new is not None
            and new.dtype == torch.int32
            and new.device == self.source.device
            and pos.dtype == torch.long
            and pos.ndim == 1
            and pos.device == new.device
            and 0 <= start < end <= self.source.size(1)
            and start % self.segment == 0
            and end == min(start + self.segment, self.source.size(1))
            and tuple(new.shape) == (1, 2 * blocks, lexical.PAGE)
            and ids.start == 0
            and ids.size(1) == offset + 2 * blocks,
            "unexpected lexical segment or request",
        )
        # Check identity again on replay, including where the tile and segment cuts differ.
        lexical._require(
            (pos == torch.arange(offset, offset + 2 * blocks, 2, device=pos.device)).all()
            & (new.reshape(1, -1) == self.source[:, start:end]).all(),
            "different block positions or clean IDs",
        )
        if self.done:
            require(
                self.ce_seen and self.counts.backward == 0, "replay outside the original backward"
            )
            self.used.add(start)
            self.counts.replay += 1
        else:
            require(start == self.counts.forward * self.segment, "forward segment order")
            self.counts.forward += 1
        return self.ranks[:, start // BLOCK : end // BLOCK].long(), None

    def finish(self):
        self.check()
        expected = range(0, self.source.size(1), self.segment)
        require(
            self.done
            and self.ce_seen
            and self.counts.builds == self.counts.backward == 1
            and self.counts.forward == len(expected)
            and self.used == set(expected)
            and self.counts.bytes == self.source.size(1),
            "incomplete forward, replay or optimizer gradient",
        )


class Research(network.Model):
    """Only an explicit row scope changes the native model's behavior."""

    _route = None

    @contextmanager
    def route_row(self):
        require(
            self.training
            and torch.is_grad_enabled()
            and self._route is None
            and self.cfg.retrieval == "lexical"
            and self.cfg.supervision == "none"
            and self.cfg.archive == "device"
            and self.table.weight.requires_grad,
            "expected an idle trainable lexical model",
        )
        row = _Row(self)
        token = self.table.weight.register_hook(row.accumulated)
        self._route = row
        try:
            yield row.counts
            row.finish()
        finally:
            if row.ce_hook is not None:
                row.ce_hook.remove()
            token.remove()
            row.ranks = row.source = None
            self._route = None

    def prepare(self, *args, **kwargs):
        if self._route is None:
            return super().prepare(*args, **kwargs)
        require(
            self.training
            and self.cfg is self._route.cfg
            and torch.is_grad_enabled()
            and not kwargs.get("read_only")
            and not kwargs.get("commit_only")
            and kwargs.get("diagnostics") is None,
            "unexpected model change or inference",
        )
        call = bind(network.Model.prepare, lexical=self._route)
        return call(self, *args, **kwargs)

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
        row = self._route
        if row is not None:
            require(
                self.training
                and self.cfg is row.cfg
                and torch.is_grad_enabled()
                and ck is True
                and policy is None
                and type(group) is int
                and group > 0,
                "expected checkpointed streamed training",
            )
            row.build(ids, segment)
        out = super().forward(
            ids, mask, t, weight, segment, group, ck, policy, evidence, teacher, seeds
        )
        if row is not None:
            row.done = True
            row.ce_hook = out[0].register_hook(row.loss_grad)
        return out
