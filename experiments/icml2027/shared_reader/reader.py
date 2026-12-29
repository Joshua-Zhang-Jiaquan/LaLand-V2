"""A real frozen two-page read shared by the neural and raw-ID predictors."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from architecture import decoder
from chain_dev import generate, mix
from data import check
from evaluation.development import slot_logits

from .route import Core, ROUTES, WORK, validate_work


class Generation(NamedTuple):
    tokens: torch.Tensor
    first: torch.Tensor
    masked: torch.Tensor


class _Cached:
    """Run the original greedy predictor on a bank already prepared for this prefix."""

    def __init__(self, m, ready):
        self.model = m
        self.ready = ready
        self.calls = 0
        self.requests = 0
        self.reveals = 0
        self.scored = 0

    def __getattr__(self, k):
        return getattr(self.model, k)

    def rotation(self, y, offset):
        check(offset == self.ready.offset and y.shape == (1, 1, 32), "wrong cached prefix")
        return self.ready.prepared[0]

    def prepare(self, y, rot, ck, training_labels, state, *, diagnostics, seeds, read_only):
        check(
            not self.requests
            and not ck
            and not training_labels
            and read_only
            and diagnostics is None
            and state is self.ready.past
            and seeds == self.ready.seed
            and bool((y == self.cfg.mask_id).all()),
            "expected one masked query",
        )
        self.requests += 1
        return *self.ready.prepared[1:], self.ready.pair, None, None

    def score_slots(self, h, bank, selection, *, copy=True):
        """The generator uses a boolean mask on every reveal, including the last."""
        check(bank is self.ready.prepared[2] and copy, "unexpected bank or copy policy")
        values = self.model.score_slots(h, bank, selection, copy=copy)
        check(bool(torch.isfinite(values).all()), "nonfinite generation logits")
        if isinstance(selection, torch.Tensor):
            check(
                selection.dtype == torch.bool
                and selection.shape == (1, 1, 32)
                and int(selection.sum()) == values.shape[0],
                "unrecognized reveal slots",
            )
            self.reveals += 1
            self.scored += values.shape[0]
        return values

    def denoise(self, y, t, rot, plan, bank):
        check(
            all(a is b for a, b in zip((rot, plan, bank), self.ready.prepared, strict=True))
            and int(t) == 4 - self.calls,
            "changed bank or reveal order",
        )
        h, x, mass = self.model.denoise(y, t, rot, plan, bank)
        check(bool(torch.isfinite(mass).all()), "invalid read")
        if not self.calls:
            self.masked = slot_logits(self.model, h, bank, (0, 0, slice(0, 4)))
        self.calls += 1
        return h, x, mass


class Ready:
    """No training or labels in this constructor. The caller supplies only a prepared block."""

    def __init__(self, stream, prepared, pair, visible, seed):
        self.model = stream.model
        self.past = stream.past
        self.offset = stream.cursor
        self.seed = seed
        self.prepared = prepared
        self.pair = pair
        self.changed = stream.core.changes
        b, s = pair.shape[:2]
        raw = prepared[2][5].ids
        check(visible.shape == (b, s, 16) and raw.shape == (b, s, 32), "unexpected shared source")
        # Feed the already gathered copy bank directly. No other index, raw
        # prefix, address labels or K/V tensor can reach the frozen reader.
        source = raw.reshape(b * s, 2, 16)
        items = list(
            zip(
                visible.reshape(b * s, 16).long().numpy(),
                source.numpy(),
                pair.reshape(b * s, 2).numpy(),
                strict=True,
            )
        )
        mass, top, use = stream.reader.address(items)
        check(
            mass.ids.shape == (b * s, 32)
            and mass.value.shape == (b * s, 4, 32)
            and top.shape == (b * s, 4)
            and use.shape == (b * s,)
            and use.dtype == torch.bool,
            "reader shape",
        )
        expected = source.clone()
        expected[~use, 1] = -1
        check(
            torch.equal(expected.flatten(1), mass.ids)
            and not bool(mass.value.masked_select(mass.ids[:, None, :] < 0).count_nonzero())
            and bool((mass.value >= 0).all())
            and bool((mass.total() <= 1 + 1e-12).all()),
            "raw reader changed or duplicated the selected support",
        )
        self.mass = mass
        self.top = top.reshape(b, s, 4)
        self.use = use.reshape(b, s)
        ordered = raw.sort(dim=-1).values
        duplicates = (ordered[..., 1:] == ordered[..., :-1]).sum((1, 2)).tolist()
        self.work = []
        for row, n in zip(stream.core.costs, duplicates, strict=True):
            row["duplicate_ids"] = n
            self.work.append(
                validate_work(
                    row, stream.route, start=stream.start, stop=stream.core.tokens, queries=s
                )
            )
        stream.start = stream.core.tokens
        stream.core.costs = [dict.fromkeys(WORK, 0) for _ in range(b)]

    @torch.inference_mode()
    def generate(self):
        """Two paired greedy controls. No later lookup or preparation."""
        check(self.pair.shape == (1, 1, 2) and self.seed is not None, "one answer block required")
        results = {}
        paired = generate.Reader(self.model, self.prepared[2], self.mass)
        for key, m in (("native", self.model), ("mixed", paired)):
            proxy = _Cached(m, self)
            first, y, pages, _ = decoder.predict(proxy, self.past, seed=self.seed)
            check(
                proxy.calls == 4
                and proxy.requests == 1
                and proxy.reveals == 4
                and proxy.scored == 32
                and torch.equal(pages, self.pair[:, 0])
                and torch.isfinite(first).all()
                and torch.isfinite(proxy.masked).all()
                and ((y >= 0) & (y < m.cfg.text_vocab)).all(),
                "incomplete generation",
            )
            results[key] = Generation(y[0], first, proxy.masked)
        return results

    @torch.inference_mode()
    def causal(self, gold):
        """Per-position native and mixed causal NLL tensors, including the 28 inactive slots."""
        b, s = self.pair.shape[:2]
        check(
            gold.shape == (b, s, 32)
            and gold.dtype == torch.long
            and gold.device.type == "cpu"
            and bool(((gold >= 0) & (gold < self.model.cfg.text_vocab)).all()),
            "invalid causal targets",
        )
        out = []
        for k in range(32):
            x = gold.clone()
            x[:, :, k:] = self.model.cfg.mask_id
            h, _, _ = self.model.denoise(x, x.new_full((b, s), 4 - k // 8), *self.prepared)
            logits = slot_logits(self.model, h, self.prepared[2], k).flatten(0, 1)
            out.append(F.cross_entropy(logits, gold[:, :, k].flatten(), reduction="none"))
            del logits, h
        base = torch.stack(out, -1).double().view(b, s, 32)
        check(bool(torch.isfinite(base).all()), "nonfinite causal loss")
        mixed = base.clone()
        mixed[:, :, :4] += self.mass.nll_delta(
            gold[:, :, :4].flatten(0, 1), base[:, :, :4].flatten(0, 1)
        ).view(b, s, 4)
        check(bool(torch.isfinite(mixed).all()), "nonfinite mixed loss")
        return base, mixed


class Stream:
    """One append-only CPU stream per cohort, with a fixed retrieval condition."""

    def __init__(self, model, reader, route):
        check(route in ROUTES, "unknown route")
        self.route = route
        self.model = model
        self.reader = reader
        self.core = self.past = None
        self.start = self.cursor = 0
        self.closed = False

    def _check(self, x):
        check(
            not self.closed
            and x.device.type == "cpu"
            and x.dtype == torch.long
            and x.ndim == 2
            and x.size(0) > 0
            and x.size(1) >= 32
            and x.size(1) % 32 == 0
            and self.cursor + x.size(1) <= self.model.cfg.max_seq
            and bool(((x >= 0) & (x < self.model.cfg.text_vocab)).all())
            and (self.core is None or self.core.batch == len(x)),
            "only aligned clean text within the same batch",
        )

    @torch.inference_mode()
    def commit(self, x):
        self._check(x)
        if self.core is None:
            self.core = Core(self.model, self.route, len(x))
        self.closed = True
        self.past = self.core.commit(x, self.past)
        self.cursor += x.size(1)
        check(self.cursor == self.core.tokens, "incomplete commitment")
        self.closed = False
        return self

    def _prepare(self, blocks, seed, readonly):
        check(
            not self.closed and self.cursor >= 64 and self.cursor > self.start,
            "at least two fresh prefix blocks and one read per boundary",
        )
        self.closed = True
        visible = torch.cat((self.past.copy_ids.chunks[-1][:, -1:].long(), blocks[:, :-1, -16:]), 1)
        rot = self.model.rotation(blocks, self.cursor)
        plan, bank, pair, _, _ = self.core.prepare(
            blocks, rot, False, False, self.past, seeds=seed, read_only=readonly
        )
        ready = Ready(self, (rot, plan, bank), pair, visible, seed)
        self.closed = not readonly
        return ready

    @torch.inference_mode()
    def prepare(self, seed=42):
        check(
            self.core is not None
            and type(seed) is int
            and self.cursor + 32 <= self.model.cfg.max_seq,
            "missing prefix or output space",
        )
        block = torch.full((self.core.batch, 1, 32), self.model.cfg.mask_id, dtype=torch.long)
        return self._prepare(block, seed, True)

    @torch.inference_mode()
    def prepare_suffix(self, x):
        """Terminal clean continuation. Each block uses only preceding committed pages."""
        self._check(x)
        return self._prepare(x.view(len(x), -1, 32), None, False)
