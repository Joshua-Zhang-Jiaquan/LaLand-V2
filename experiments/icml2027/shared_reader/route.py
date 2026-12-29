"""One prefix decision, a common K/V read and a single copy-ID gather per block."""

from types import SimpleNamespace

import torch

import model as block
from architecture import lexical, memory, network
from architecture.archive import Pages
from bridge_probe.conditional import ConditionalIndex
from bridge_probe.index import CAPACITY, PAGE
from confirmation_training.binding import bind
from data import check

ROUTES = ("native", "protected")
WORK = (
    "committed_pages",
    "indexed_pages",
    "index_queries",
    "native_queries",
    "protected_queries",
    "lexical_postings",
    "bridge_postings",
    "frequency_reads",
    "candidate_pages",
    "prepared_blocks",
    "key_pages",
    "value_pages",
    "copy_id_pages",
    "pointer_extra_lookups",
    "duplicate_pages",
    "duplicate_ids",
    "index_bytes",
    "raw_reserved_bytes",
    "raw_used_bytes",
)


def validate_work(work, route, *, start, stop, queries):
    """Per row, between the previous and current committed token cursors."""
    check(
        set(work) == set(WORK)
        and route in ROUTES
        and all(type(x) is int and x >= 0 for x in (*work.values(), start, stop, queries))
        and 0 <= start < stop <= CAPACITY * PAGE
        and start % 32 == stop % 32 == 0
        and 0 < queries <= (stop - start) // 32,
        "invalid work envelope",
    )
    q = queries
    n = (stop - start) // PAGE
    protected = route == "protected"
    expected = dict(
        committed_pages=n,
        indexed_pages=n - int(protected and start == 0),
        index_queries=q,
        native_queries=0 if protected else q,
        protected_queries=q if protected else 0,
        lexical_postings=q * 62,
        prepared_blocks=q,
        key_pages=q * 3,
        value_pages=q * 3,
        copy_id_pages=q * 2,
        pointer_extra_lookups=0,
        duplicate_pages=0,
        index_bytes=(8 if protected else 6) * 2**20,
        raw_reserved_bytes=CAPACITY * PAGE * 4 if protected else stop * 4,
        raw_used_bytes=stop * 4,
    )
    check(
        all(work[k] == v for k, v in expected.items()) and work["duplicate_ids"] <= 31 * q,
        "wrong query, storage or gather count",
    )
    if protected:
        check(
            30 * q <= work["bridge_postings"] <= 62 * q
            and work["bridge_postings"] % 2 == 0
            and work["frequency_reads"] <= 30 * q
            and 4 * q <= work["candidate_pages"] <= 66 * q + work["bridge_postings"],
            "wrong protected candidate work",
        )
    else:
        check(
            work["bridge_postings"] == work["frequency_reads"] == 0
            and work["candidate_pages"] == 62 * q,
            "wrong lexical candidate work",
        )
    return work


class _Read:
    """Verify and count actual archive calls. No payload is fetched for verification."""

    def __init__(self, source, expected, costs, field):
        self.source = source
        self.expected = expected
        self.costs = costs
        self.field = field
        self.used = False

    def _read(self, ids, method):
        check(not self.used and torch.equal(ids, self.expected), "unexpected archive visit")
        self.used = True
        for row in self.costs:
            row[self.field] += ids.shape[1] * ids.shape[2]
        return method(ids)

    def token_read(self, ids):
        return self._read(ids, self.source.token_read)

    def fetch(self, ids):
        return self._read(ids, self.source.fetch)


class Core:
    """Bind the original prepare bytecode privately. Never modify a live class or module."""

    commit = network.Model.commit

    def __init__(self, model, route, batch):
        c = model.cfg
        check(
            route in ROUTES
            and not model.training
            and model.bos.device.type == "cpu"
            and model.prepare.__func__ is network.Model.prepare
            and model.commit.__func__ is network.Model.commit
            and c.decoder == "diffusion"
            and c.retrieval == "lexical"
            and c.archive == "device"
            and c.memory == "additive"
            and c.correction == "surviving"
            and c.copy_dim == 64
            and c.location == "local"
            and c.refinement == "none"
            and c.rounds == 1,
            "need a frozen CPU S17-style model",
        )
        self.model = model
        self.batch = batch
        self.route = route
        self.protected = route == "protected"
        self.costs = [dict.fromkeys(WORK, 0) for _ in range(batch)]
        self.tokens = 0
        self.changes = None
        if self.protected:
            # Share one append-only int32 archive. The posts and copy head see
            # the same underlying bytes. No hidden native lexical index exists.
            self.raw = torch.empty((batch, CAPACITY, PAGE), dtype=torch.int32)
            self.indices = [ConditionalIndex() for _ in range(batch)]
            for row, index in zip(self.raw, self.indices, strict=True):
                index.tokens = row.numpy()

    @property
    def copy_head(self):
        # A cached bound method would retain the entire raw index until cyclic GC.
        return SimpleNamespace(prepare=self._copy)

    def _bound(self):
        # Keep the private dependencies on this call stack only.
        if self.protected:
            raw = SimpleNamespace(Pages=SimpleNamespace(append=self._append))
        else:
            raw = network.archive
        return bind(
            network.Model.prepare,
            archive=raw,
            lexical=SimpleNamespace(lookup=self._lookup),
            memory=SimpleNamespace(partition=self._partition),
        )

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _choose(self):
        """Current prefix only. No current clean block, query type or answer is supplied."""
        selected = []
        for i, index in enumerate(self.indices):
            route = index.compare_routes()
            chosen = route.protected
            check(
                chosen[0] == route.lexical[0]
                and 0 <= min(chosen) <= max(chosen) < index.size - 1
                and chosen[0] != chosen[1],
                "invalid protected route",
            )
            self.flags[i].append(chosen != route.lexical)
            row = self.costs[i]
            row["index_queries"] += 1
            row["protected_queries"] += 1
            row["lexical_postings"] += 62
            row["bridge_postings"] += route.posting_slots - 62
            row["frequency_reads"] += route.count_reads
            row["candidate_pages"] += route.staged_pages
            selected.append(chosen)
        return torch.tensor(selected, dtype=torch.long)

    def _extend(self, pages):
        for index, x, row in zip(self.indices, pages, self.costs, strict=True):
            old = index.size
            index.extend(x.numpy().reshape(-1))
            row["indexed_pages"] += index.size - max(old, 1)
        self.tokens += pages.size(1) * PAGE

    def _append(self, prior, new):
        check(
            self.protected
            and self.mode in ("commit", "suffix")
            and not self.written
            and new.dtype == torch.int32
            and new.ndim == 3
            and new.size(2) == PAGE
            and (0 if prior is None else prior.size(1)) == self.tokens // PAGE,
            "duplicate or unaligned protected append",
        )
        self.written = True
        if self.mode == "commit":
            self._extend(new)
        else:
            for current in new.split(2, 1):
                # Snapshot the prefix decision before this block enters the table.
                self.decisions.append(self._choose())
                self._extend(current)
        return Pages((self.raw[:, : self.tokens // PAGE],))

    def _lookup(self, new, pos, offset, prior, ids, batch, *, skip, diagnostics, text_vocab):
        check(
            not self.looked
            and skip == (self.mode == "commit")
            and batch == self.batch
            and (new is None) == (self.mode == "read")
            and torch.equal(pos, offset + 2 * torch.arange(len(pos))),
            "duplicate or shifted lookup",
        )
        self.looked = True
        count = 0 if new is None else new.size(1)
        check(ids.size(1) == offset + count, "wrong ID cursor")
        for row in self.costs:
            row["committed_pages"] += count
            row["raw_used_bytes"] = ids.size(1) * PAGE * 4
        if not self.protected:
            selected, carry = lexical.lookup(
                new,
                pos,
                offset,
                prior,
                ids,
                batch,
                skip=skip,
                diagnostics=diagnostics,
                text_vocab=text_vocab,
            )
            self.tokens += count * PAGE
            for row in self.costs:
                row["indexed_pages"] += count
                row["index_bytes"] = carry[0].numel() * carry.element_size()
                row["raw_reserved_bytes"] = row["raw_used_bytes"]
                if not skip:
                    n = selected.size(1)
                    row["index_queries"] += n
                    row["native_queries"] += n
                    row["lexical_postings"] += n * selected.size(2)
                    row["candidate_pages"] += n * selected.size(2)
            if not skip:
                self.changes = torch.zeros((batch, len(pos)), dtype=torch.bool)
            return selected, carry
        check(
            prior is None
            and self.written == (new is not None)
            and self.tokens == ids.size(1) * PAGE
            and len(ids.chunks) == 1
            and self.raw.data_ptr() == ids.chunks[0].data_ptr(),
            "separate raw table",
        )
        for row, index in zip(self.costs, self.indices, strict=True):
            storage = index.storage
            row["index_bytes"] = sum(
                storage[k] for k in ("posting_bytes", "lexical_bytes", "frequency_bytes")
            )
            row["raw_reserved_bytes"] = storage["allocated_raw_bytes"]
            check(
                storage["used_raw_bytes"] == row["raw_used_bytes"], "inconsistent protected prefix"
            )
        if skip:
            return None, None
        if self.mode == "read":
            self.decisions.append(self._choose())
        self.changes = torch.tensor(self.flags, dtype=torch.bool)
        check(
            len(self.decisions) == len(pos) and self.changes.shape == (batch, len(pos)),
            "missing decision",
        )
        # The frozen routing.select consumes the first two slots. No other
        # candidate metadata is needed by this evaluation-only plan.
        return torch.stack(self.decisions, dim=1), None

    def _partition(self, scan, pos, chosen, keys, values, mode, disable_sparse):
        check(
            self.looked
            and self.selected is None
            and mode == "surviving"
            and not disable_sparse
            and chosen.shape == (self.batch, len(pos), 2)
            and bool(((chosen >= 0) & (chosen < pos[None, :, None] - 1)).all())
            and not bool((chosen[..., 0] == chosen[..., 1]).any()),
            "noncausal or duplicate selected pages",
        )
        self.selected = chosen
        recent = (pos - 1)[None, :, None].expand(self.batch, -1, -1)
        ids = torch.cat((recent, chosen), -1)
        k = _Read(keys, ids, self.costs, "key_pages")
        v = _Read(values, ids, self.costs, "value_pages")
        state, rk, rv, valid, count = memory.partition(
            scan, pos, chosen, k, v, mode, disable_sparse
        )
        check(
            k.used and v.used and bool(valid.all()) and bool((count == (pos - 3) * PAGE).all()),
            "wrong recency or selected contribution count",
        )
        removed = block.state_of(rk[:, :, :, PAGE:], rv[:, :, :, PAGE:], valid[:, :, PAGE:])
        check(torch.equal(state, scan.old - removed), "selected contributions remain in background")
        for row in self.costs:
            row["prepared_blocks"] += len(pos)
        return state, rk, rv, valid, count

    def _copy(self, archive, chosen, values, valid, shuffle):
        check(
            self.selected is chosen and not self.copied and not shuffle,
            "pointer needs exactly the same selected pair",
        )
        self.copied = True
        source = _Read(archive, chosen, self.costs, "copy_id_pages")
        read = self.model.copy_head.prepare(source, chosen, values, valid, shuffle)
        check(source.used and bool(read.valid.all()), "copy payload absent")
        return read

    def prepare(
        self,
        blocks,
        rot,
        ck,
        training_labels,
        past,
        commit_only=False,
        diagnostics=None,
        *,
        seeds=None,
        read_only=False,
    ):
        check(
            not ck
            and not training_labels
            and diagnostics is None
            and not self.model.training
            and self.batch == blocks.size(0)
            and (0 if past is None else past.keys.size(1) * PAGE) == self.tokens,
            "unexpected read or caller control",
        )
        self.mode = "commit" if commit_only else "read" if read_only else "suffix"
        self.flags = [[] for _ in range(self.batch)]
        self.decisions = []
        self.written = self.looked = self.copied = False
        self.selected = None
        result = self._bound()(
            self, blocks, rot, False, False, past, commit_only, seeds=seeds, read_only=read_only
        )
        check(self.looked and self.copied != commit_only, "expected one preparation")
        return result
