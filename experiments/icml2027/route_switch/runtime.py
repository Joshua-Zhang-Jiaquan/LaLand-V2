"""Single-row CPU prototype. Decide from prefix IDs before preparing the neural bank."""

from types import SimpleNamespace
from typing import NamedTuple

import torch

from architecture import decoder
from chain_dev import generate, mix
from data import check
from shared_reader import reader, route
from signature_dev import decisions


class _Search:
    """Keep the direct pair already computed inside the protected index."""

    def __init__(self, index):
        self.index = index

    def __getattr__(self, name):
        return getattr(self.index, name)

    def compare_routes(self):
        both = self.index.compare_routes()
        self.lexical = both.lexical
        return both


class _Proposal(NamedTuple):
    lexical: torch.Tensor
    protected: torch.Tensor
    ids: torch.Tensor
    address: mix.Mass
    decision: decisions.Decision

    @property
    def selected(self):
        return self.protected if self.decision.lookup else self.lexical


class _Core(route.Core):
    def __init__(self, model, observer):
        super().__init__(model, "protected", 1)
        self.indices = [_Search(self.indices[0])]
        self.observer = observer
        self.proposals = []

    def _choose(self):
        # Core._append invokes this before inserting each clean suffix block.
        # A masked generation query invokes it once, without any append.
        protected = super()._choose()
        index = self.indices[0]
        lexical = torch.tensor([index.lexical], dtype=torch.long)
        check(
            16 * index.size == self.tokens
            and lexical[0, 0] == protected[0, 0]
            and bool(((lexical >= 0) & (lexical < index.size - 1)).all())
            and lexical[0, 0] != lexical[0, 1],
            "noncausal lexical fallback",
        )
        visible = self.raw[0, index.size - 1].long()
        ids = self.raw[0, protected[0]].long()
        self.observer.address([(visible.numpy(), ids.numpy(), protected[0].numpy())])
        mass, _, use, (decision,) = self.observer.traces.pop()
        expected = ids.clone()
        if not use.item():
            expected[1] = -1
        check(
            torch.equal(expected.view(1, 32), mass.ids)
            and mass.value.shape == (1, 4, 32)
            and not mass.value.masked_select(mass.ids[:, None] < 0).count_nonzero()
            and bool((mass.value >= 0).all())
            and bool((mass.total() <= 1 + 1e-12).all()),
            "inconsistent protected support",
        )
        proposal = _Proposal(lexical, protected, ids, mass, decision)
        self.proposals.append(proposal)
        return proposal.selected

    def _partition(self, scan, pos, chosen, *args):
        check(
            len(self.proposals) == len(pos)
            and torch.equal(chosen, torch.stack([x.selected for x in self.proposals], 1)),
            "the switch must precede the K/V gather",
        )
        return super()._partition(scan, pos, chosen, *args)


class Ready:
    """One selected bank per boundary. No index or additional K/V reads during decoding."""

    def __init__(self, stream, prepared, pair, seed):
        self.model, self.past, self.offset = stream.model, stream.past, stream.cursor
        self.prepared, self.pair, self.seed = prepared, pair, seed
        core = stream.core
        proposals, core.proposals = core.proposals, []
        self.decisions = tuple(x.decision for x in proposals)
        self.accepted = torch.tensor([[x.lookup for x in self.decisions]], dtype=torch.bool)
        self.lexical = torch.stack([x.lexical for x in proposals], 1)
        self.protected = torch.stack([x.protected for x in proposals], 1)
        active = [x.address for x in proposals if x.decision.lookup]
        self.address = (
            mix.Mass(*(torch.cat(col) for col in zip(*active, strict=True))) if active else None
        )
        raw = prepared[2][5].ids
        for j, proposal in enumerate(proposals):
            # The first page is shared. Only accepted proposals can supply mixture mass.
            n = 32 if proposal.decision.lookup else 16
            check(torch.equal(raw[0, j, :n], proposal.ids.flatten()[:n]), "copy support changed")
        ordered = raw.sort(-1).values
        row = core.costs[0]
        row["duplicate_ids"] = int((ordered[..., 1:] == ordered[..., :-1]).sum())
        q = len(proposals)
        route.validate_work(row, "protected", start=stream.start, stop=core.tokens, queries=q)
        # The inherited counters describe the search, K/V and normal copy gather.
        # Charge the separate pre-bank raw-ID gather even on a declined query.
        self.work = dict(
            row,
            pointer_extra_lookups=q,
            gate_visible_pages=q,
            gate_id_pages=2 * q,
            gate_decisions=q,
            accepted=len(active),
            declined=q - len(active),
            lexical_pairs_reused=q,
            bank_preparations=1,
            reveal_rounds=0,
            generated_slots=0,
            causal_slots=0,
            mixed_causal_slots=0,
        )
        stream.start = core.tokens
        core.costs = [dict.fromkeys(route.WORK, 0)]

    @torch.inference_mode()
    def generate(self):
        check(self.pair.shape == (1, 1, 2) and self.seed is not None, "one answer block required")
        model = self.model
        if self.address is not None:
            model = generate.Reader(model, self.prepared[2], self.address)
        cached = reader._Cached(model, self)
        first, y, pages, _ = decoder.predict(cached, self.past, seed=self.seed)
        check(
            cached.calls == cached.reveals == 4
            and cached.requests == 1
            and cached.scored == 32
            and torch.equal(pages, self.pair[:, 0])
            and torch.isfinite(first).all()
            and torch.isfinite(cached.masked).all()
            and ((y >= 0) & (y < model.cfg.text_vocab)).all(),
            "incomplete selected generation",
        )
        self.work["reveal_rounds"] += cached.reveals
        self.work["generated_slots"] += cached.scored
        return reader.Generation(y[0], first, cached.masked)

    @torch.inference_mode()
    def causal(self, gold):
        """All 32 shifted per-slot NLLs. Only accepted blocks use the four-slot mixture."""
        active = self.accepted.flatten()

        def delta(ids, nll):
            out = torch.zeros_like(nll)
            if self.address is not None:
                out[active] = self.address.nll_delta(ids[active], nll[active])
            return out

        view = SimpleNamespace(
            model=self.model,
            prepared=self.prepared,
            pair=self.pair,
            mass=SimpleNamespace(nll_delta=delta),
        )
        base, scored = reader.Ready.causal(view, gold)
        self.work["causal_slots"] += gold.numel()
        self.work["mixed_causal_slots"] += mix.ACTIVE * self.work["accepted"]
        return torch.where(self.accepted[..., None], scored, base)


class Stream(reader.Stream):
    """One prefix at a time, with clean commitments independent of previous decisions."""

    def __init__(self, model, reader, signature, gate):
        super().__init__(model, reader, "protected")
        check(mix.BETA == 0.5 and mix.ACTIVE == 4, "unexpected address policy")
        self.core = _Core(model, decisions.Observer(reader, signature, gate))

    def _prepare(self, blocks, seed, readonly):
        check(
            not self.closed and self.cursor >= 64 and self.cursor > self.start,
            "expected a fresh committed boundary",
        )
        self.closed = True
        rot = self.model.rotation(blocks, self.cursor)
        plan, bank, pair, _, _ = self.core.prepare(
            blocks, rot, False, False, self.past, seeds=seed, read_only=readonly
        )
        ready = Ready(self, (rot, plan, bank), pair, seed)
        self.closed = not readonly
        return ready
