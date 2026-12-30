"""Verify the frozen two-row causal scores, then measure one-row execution separately.

Replay(n, index) uses integer context length and global document index as in
route_switch.text. Only parent sums enter the aggregate. The one-row comparison
covers all 32 positions per block. Its public work counters exclude the two
reference passes, address audits and independent checks of the private panel.
"""

from collections import Counter
from itertools import islice
import math

import numpy as np
import torch

from chain_transfer import training
from data import check
from evaluation import development as dev
import shared_reader
from shared_dev import audit, protocol
from signature_dev.decisions import Observer
from . import runtime, text


def _batch(root, offset, panels):
    item = next(islice(protocol.inputs(root, "text"), offset // 2, None), None)
    check(item is not None and item[0] == "text", "missing causal batch")
    docs, domain, start = item[1]
    check(
        (domain, start) == divmod(offset, 64)
        and docs.shape == (2, 16384)
        and docs.dtype == np.dtype("<u4"),
        "changed text batch or order",
    )
    docs = docs.copy()
    for j, doc in enumerate(docs):
        suffix = dev._digest(doc[-256:])
        for n in text.SIZES:
            source = dev._digest(doc[-n:])
            for panel in panels:
                row = panel[str(n)][offset + j]
                check(row["fingerprint"] == source and row["suffix"] == suffix, "changed input")
    return docs


def _prepare(stream, seq):
    return stream.commit(seq[:, :-256]).prepare_suffix(seq[:, -256:])


def _parent(model, observer, trace, docs, seq, records, route):
    """Repeat one original batch and independently bind its pairs to the visible prefix."""
    protected = route == "protected"
    reader = (
        Observer(observer.reader, observer.model, observer.gate) if protected else observer.reader
    )
    ready = _prepare(shared_reader.Stream(model, reader, route), seq)
    items = []
    for j, row in enumerate(records):
        check(
            ready.pair[j].tolist() == row["pairs"]
            and int(ready.changed[j].sum()) == row["changed_companion"]
            and int(ready.use[j].sum()) == row["use_both"],
            "changed parent pages or selector usage",
        )
        items.extend(
            training.take(docs[j, :cut], pair)
            for cut, pair in zip(
                range(seq.size(1) - 256, seq.size(1), 32), row["pairs"], strict=True
            )
        )
    raw = torch.from_numpy(np.stack([item[1] for item in items])).reshape(2, 8, 32)
    check(torch.equal(ready.prepared[2][5].ids, raw), "changed parent copy source")
    if protected:
        check(len(reader.traces) == 1 and reader.traces[0][3] == trace[3], "changed signatures")
        mass, top, use = trace[:3]
    else:
        mass, top, use = observer.reader.address(items)
    check(
        torch.equal(ready.mass.ids, mass.ids)
        and torch.equal(ready.mass.value, mass.value)
        and torch.equal(ready.top.flatten(0, 1), top)
        and torch.equal(ready.use.flatten(), use),
        "changed parent address",
    )
    base, mixed = ready.causal(seq[:, -256:].reshape(2, 8, 32))
    error = _verify_totals(base, mixed, records)
    return base.sum(-1).tolist(), mixed.sum(-1).tolist(), error


def _verify_totals(base, mixed, records):
    check(
        base.shape == mixed.shape == (2, 8, 32)
        and base.dtype == mixed.dtype == torch.float64
        and len(records) == 2
        and torch.equal(base[:, :, 4:], mixed[:, :, 4:]),
        "wrong causal extent or modified inactive slots",
    )
    errors = []
    for j, row in enumerate(records):
        for key, scores in (
            ("native_nll", base[j]),
            ("mixed_nll", mixed[j]),
            ("inactive_nll", base[j, :, 4:]),
        ):
            total = float(scores.sum())
            audit.close(total, row[key], tolerance=1e-7)
            errors.append(abs(total - row[key]))
    return max(errors)


def _work(work, n, accepted):
    # Runtime adds the extra gate gather to the original protected search counters.
    extra = dict(
        pointer_extra_lookups=8,
        gate_visible_pages=8,
        gate_id_pages=16,
        gate_decisions=8,
        accepted=accepted,
        declined=8 - accepted,
        lexical_pairs_reused=8,
        bank_preparations=1,
        reveal_rounds=0,
        generated_slots=0,
        causal_slots=256,
        mixed_causal_slots=4 * accepted,
    )
    check(
        set(work) == set(shared_reader.WORK) | set(extra)
        and all(type(work[k]) is int and work[k] == v for k, v in extra.items()),
        "unexpected one-row causal work",
    )
    parent = {k: work[k] for k in shared_reader.WORK}
    parent["pointer_extra_lookups"] = 0
    shared_reader.validate_work(parent, "protected", start=0, stop=n, queries=8)


def _one(model, observer, trace, seq, rows, row, blocks):
    stream = runtime.Stream(model, observer.reader, observer.model, observer.gate)
    ready = _prepare(stream, seq[row : row + 1])
    sl = slice(8 * row, 8 * (row + 1))
    decisions = tuple(trace[3][sl])
    accepted = torch.tensor([d.lookup for d in decisions], dtype=torch.bool)
    selected = [rows[int(keep)]["pairs"][j] for j, keep in enumerate(accepted.tolist())]
    check(
        ready.decisions == decisions
        and torch.equal(ready.accepted[0], accepted)
        and ready.lexical[0].tolist() == rows[0]["pairs"]
        and ready.protected[0].tolist() == rows[1]["pairs"]
        and ready.pair[0].tolist() == selected
        and ready.address is not None
        and torch.equal(ready.address.ids, trace[0].ids[sl][accepted]),
        "one-row signature, page or support mismatch",
    )
    address_error = float((ready.address.value - trace[0].value[sl][accepted]).abs().max())
    actual = ready.causal(seq[row : row + 1, -256:].reshape(1, 8, 32))
    _work(ready.work, seq.size(1), int(accepted.sum()))
    expected = [
        blocks["protected_copy" if d.lookup else "lexical_neural"][j]
        for j, d in enumerate(decisions)
    ]
    check(
        actual.shape == (1, 8, 32)
        and actual.dtype == torch.float64
        and torch.isfinite(actual).all()
        and math.isfinite(address_error),
        "invalid one-row scores",
    )
    sums = actual[0].sum(-1).tolist()
    diff = [abs(x - y) for x, y in zip(sums, expected, strict=True)]
    return (
        ready.work,
        max(diff),
        abs(math.fsum(sums) - math.fsum(expected)),
        address_error,
        sum(v != 0 for v in diff),
    )


class Replay:
    """One callback per mixed document. A partial verification has no public summary."""

    def __init__(self, model, root, observer, native, protected):
        self.model, self.root, self.observer = model, root, observer
        self.panels = (native, protected)
        choices = text._choices(observer.traces)
        self.pending = {
            (n, i)
            for j, n in enumerate(text.SIZES)
            for i, flags in enumerate(choices[j])
            if flags.any() and not flags.all()
        }
        self.work = Counter()
        self.completed = self.changed = 0
        self.parent_error = self.block_error = self.doc_error = self.address_error = 0.0

    def __call__(self, n, index):
        check(type(n) is type(index) is int and (n, index) in self.pending, "unexpected replay")
        check(
            torch.is_inference_mode_enabled()
            and torch.is_autocast_enabled("cpu")
            and torch.get_autocast_dtype("cpu") == torch.bfloat16
            and not torch.is_autocast_cache_enabled(),
            "expected inference with uncached CPU BF16 autocast",
        )
        row = index % 2
        offset = index - row
        docs = _batch(self.root, offset, self.panels)[:, -n:]
        seq = torch.tensor(docs.astype("int64"))
        trace = self.observer.traces[offset + text.SIZES.index(n)]
        a, b = [panel[str(n)][offset : offset + 2] for panel in self.panels]
        args = self.model, self.observer, trace, docs, seq
        lexical, _, e1 = _parent(*args, a, "native")
        neural, copy, e2 = _parent(*args, b, "protected")
        blocks = dict(
            lexical_neural=lexical[row], protected_neural=neural[row], protected_copy=copy[row]
        )
        work, block, doc, address, changed = _one(
            self.model, self.observer, trace, seq, (a[row], b[row]), row, blocks
        )
        audit.collect_work(self.work, work)
        self.parent_error = max(self.parent_error, e1, e2)
        self.block_error = max(self.block_error, block)
        self.doc_error = max(self.doc_error, doc)
        self.address_error = max(self.address_error, address)
        self.changed += changed
        self.pending.remove((n, index))
        self.completed += 1
        return blocks

    def summary(self):
        check(not self.pending, "incomplete mixed document replay")
        count = self.completed
        return dict(
            mixed_documents=count,
            parent_batches=count,
            parent_route_documents=4 * count,
            parent_totals_checked=12 * count,
            parent_blocks=32 * count,
            protected_decisions=16 * count,
            one_row_blocks=8 * count,
            changed_block_sums=self.changed,
            max_parent_nll_error=self.parent_error,
            max_block_nll_error=self.block_error,
            max_document_nll_error=self.doc_error,
            max_address_mass_error=self.address_error,
            work=dict(self.work),
        )
