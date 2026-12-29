"""A private builder for a single prefix. No training, queries or published partial states."""

from types import SimpleNamespace

import torch
from torch.nn.modules import module as hooks

from architecture import Model, ModelConfig, archive, lexical, memory, network
from confirmation_training.binding import bind
from data import check

from .layout import BLOCK, PAGE, estimate, layout


def _scope(m, ids, seeds):
    check(type(m) is Model and type(m.cfg) is ModelConfig, "native research model required")
    c = m.cfg
    check(
        c.retrieval == "lexical"
        and c.supervision == "none"
        and c.correction == "surviving"
        and c.memory == "additive"
        and c.refinement == "none"
        and c.location == "local"
        and c.rounds == 1
        and c.decoder == "diffusion"
        and c.adjusted
        and c.hierarchy
        and c.copy_dim == 64
        and c.archive == "device"
        and c.teacher_dim == c.latent_width == 0
        and m.refiner is None
        and m.copy_head is not None
        and m.gates.forget is m.gates.write is None,
        "requires the additive lexical S17 configuration",
    )
    check(
        not torch.is_grad_enabled()
        and torch.get_num_threads() == 1
        and (
            not torch.is_autocast_enabled("cpu")
            or (
                torch.get_autocast_dtype("cpu") == torch.bfloat16
                and not torch.is_autocast_cache_enabled()
            )
        ),
        "one CPU thread, FP32 or uncached BF16",
    )
    check(
        type(ids) is torch.Tensor
        and ids.device.type == "cpu"
        and ids.layout == torch.strided
        and ids.dtype == torch.long
        and ids.ndim == 2
        and 1 <= len(ids) <= 8
        and 0 < ids.size(1) <= min(16384, c.max_seq)
        and ids.size(1) % BLOCK == 0,
        "expected 1–8 short aligned CPU rows",
    )
    check(
        type(seeds) is int
        or (
            type(seeds) in (tuple, list)
            and len(seeds) == len(ids)
            and all(type(v) is int for v in seeds)
        ),
        "expected one integer seed or one per row",
    )
    names = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    check(
        not any(getattr(hooks, "_global" + k, None) for k in names)
        and not set(vars(m)).intersection(("commit", "prepare", "_pages", "embed", "rotation")),
        "global hooks and method overrides are unsupported",
    )
    for layer in m.modules():
        check(
            not layer.training
            and "forward" not in vars(layer)
            and getattr(layer, "_compiled_call_impl", None) is None
            and not any(getattr(layer, name) for name in names),
            "ordinary eval modules without hooks required",
        )
    check(
        all(
            type(t) in (torch.Tensor, torch.nn.Parameter) and t.is_cpu and t.dtype == torch.float32
            for t in (*m.parameters(), *m.buffers())
        ),
        "CPU FP32 source required",
    )


class _PrivatePrior:
    """Narrow adapter for the gather-then-clone protocol of lexical._append.

    We own the prior. Its only reader receives independent gathered values.
    Transfer the table exactly once at the native clone site, then expire.
    """

    def __init__(self, table):
        self.table = table
        self.read = False

    def gather(self, dim, indices):
        check(not self.read and dim == 1 and indices.size(-1) == 2, "unexpected prior read")
        old = self.table.gather(dim, indices)
        check(old.data_ptr() != self.table.data_ptr(), "aliased predecessor read")
        self.read = True
        return old

    def clone(self):
        check(self.read and self.table is not None, "posting transfer before read or reused")
        table, self.table = self.table, None
        return table


class _Builder:
    """Only Model.commit sees intermediate carries. Discard this builder on any error."""

    names = ("keys", "values", "route", "copy_ids")

    def __init__(self, model, ids, single):
        self.model = model
        self.single = single
        self.batch, self.tokens = ids.shape
        self.cuts, self.groups, _ = layout(self.tokens)
        self.dtype = torch.bfloat16 if torch.is_autocast_enabled("cpu") else torch.float32
        self.past = self.table = None
        self.buffers = {}
        self.step = self.group = self.used = self.offset = 0
        self.copied = self.reused = self.omitted = 0

    def __getattr__(self, key):
        return getattr(self.model, key)

    def _scan(self, per, forget, write, past, width, offload):
        check(
            forget is write is width is None
            and not offload
            and past is self.past
            and per.dtype == torch.float32
            and per.size(1) == self.cuts[self.step],
            "unexpected scan",
        )
        initial = torch.zeros_like(per[:, :1]) if past is None else past.full
        acc = memory.advance(initial, per, None)
        # The exclusive bank uses past.prior only on a query. Keep both clones for the next read.
        self.omitted += per.numel() // 2 * per.element_size()
        return memory.Scan(
            None, None, acc[:, -2:-1].clone(), acc[:, -1:].clone(), None, None, None, None
        )

    def _append(self, past, x):
        name = self.names[len(self.outputs)]
        check(
            past is (None if self.past is None else getattr(self.past, name))
            and x.shape[:2] == (self.batch, self.cuts[self.step]),
            "unexpected append order or extent",
        )
        if name == "route":
            check(x.shape[2:] == (0,), "expected empty lexical route")
            result = archive.Pages.append(past, x)
        else:
            ids = name == "copy_ids"
            shape = (PAGE,) if ids else (self.cfg.kv_heads, PAGE, self.cfg.dh)
            check(
                x.shape[2:] == shape and x.dtype == (torch.int32 if ids else self.dtype),
                "page layout",
            )
            capacity = self.groups[self.group]
            prefix = past.chunks if past is not None else ()
            if (
                self.used == 0
                and x.size(1) == capacity
                and (self.single == "native" or self.single == "compact" and name != "values")
            ):
                check(len(prefix) == self.group, "unexpected single-piece frontier")
                if self.single == "compact":
                    check(
                        x.untyped_storage().nbytes() == x.numel() * x.element_size(),
                        "noncompact source",
                    )
                # Never reused for writing. These pages are already in native format.
                result = archive.Pages((*prefix, x))
                self.outputs.append(result)
                return result
            if not self.used:
                self.buffers[name] = x.new_empty((self.batch, capacity, *shape))
            else:
                prefix = prefix[:-1]
            buffer = self.buffers[name]
            end = self.used + x.size(1)
            check(end <= capacity and len(prefix) == self.group, "page group boundary")
            buffer[:, self.used : end].copy_(x)
            self.copied += x.numel() * x.element_size()
            visible = buffer if end == capacity else buffer[:, :end]
            result = archive.Pages((*prefix, visible))
        self.outputs.append(result)
        return result

    def _postings(self, new, offset, prior, query):
        check(
            not query
            and offset == self.offset
            and prior is self.table
            and new.size(1) == self.cuts[self.step]
            and not self.written,
            "unexpected lexical read or duplicate write",
        )
        lease = None if prior is None else _PrivatePrior(prior)
        internal, result = lexical._append(new, offset, lease, False)
        check(internal is None, "unexpected internal predecessors")
        if lease is not None:
            check(lease.table is None and result is prior, "incomplete private transfer")
            self.reused += 1
        self.written = True
        self.table = result
        return None, result

    def _archive(self):
        return SimpleNamespace(Pages=SimpleNamespace(append=self._append))

    def _pages(self, blocks, rot, past, ck, keep, offload, streamed):
        check(not any((ck, keep, offload, streamed)), "expected resident inference")
        pages = bind(Model._pages, archive=self._archive(), memory=SimpleNamespace(scan=self._scan))
        return pages(self.model, blocks, rot, past, ck, keep, offload, streamed)

    def prepare(self, blocks, rot, ck, training_labels, past, commit_only, diagnostics, *, seeds):
        check(
            not ck
            and not training_labels
            and commit_only
            and diagnostics is None
            and past is self.past
            and blocks.shape == (self.batch, self.cuts[self.step] // 2, BLOCK),
            "only chronological clean writes",
        )
        self.outputs = []
        self.written = False
        # Already in no_grad. The undecorated lookup retains all native input guards.
        lookup = bind(lexical.lookup.__wrapped__, _append=self._postings)
        prepare = bind(
            Model.prepare, archive=self._archive(), lexical=SimpleNamespace(lookup=lookup)
        )
        result = prepare(self, blocks, rot, False, False, past, True, seeds=seeds)
        check(
            type(result) is network.Carry
            and self.written
            and result.index is self.table
            and all(
                x is getattr(result, name) for name, x in zip(self.names, self.outputs, strict=True)
            ),
            "partial or inconsistent carry",
        )
        self.used += self.cuts[self.step]
        self.offset += self.cuts[self.step]
        if self.used == self.groups[self.group]:
            self.group += 1
            self.used = 0
        self.step += 1
        self.past = result
        return result

    def counts(self, state):
        check(
            state is self.past
            and self.step == len(self.cuts)
            and self.group == len(self.groups)
            and not self.used
            and self.offset * PAGE == self.tokens
            and all(
                tuple(t.size(1) for t in getattr(state, k).chunks) == self.groups
                for k in self.names
            ),
            "unfinished prefix",
        )
        counts = estimate(
            self.tokens,
            self.batch,
            self.cfg.kv_heads,
            self.cfg.dh,
            state.keys.chunks[0].element_size(),
            single=self.single,
        )
        check(
            counts["packed_archive_copy_bytes"] == self.copied
            and counts["index_reuses"] == self.reused
            and counts["index_bytes"] == self.table.numel() * self.table.element_size()
            and counts["omitted_old_cat_bytes"] == self.omitted,
            "storage accounting mismatch",
        )
        return counts


@torch.no_grad()
def run(m, ids, *, seeds, single="copy"):
    _scope(m, ids, seeds)
    check(
        type(single) is str and single in ("copy", "compact", "native"),
        "invalid single-piece policy",
    )
    owner = _Builder(m, ids, single)
    state = Model.commit(owner, ids, seeds=seeds)
    return state, owner.counts(state)
