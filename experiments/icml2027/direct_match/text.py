"""Measure all 256 suffix tokens. Replay actual parent blocks for nonuniform decisions."""

import math

import numpy as np
import torch

from analysis_dev.conditional_cpu import load_cpu
from confirmation_training.binding import bind
from data import check
from route_switch import causal
from route_switch import text as reference

from . import decisions
from .generation import CELLS, PAIRS

_estimates = bind(reference._estimates, CELLS=CELLS, PAIRS=PAIRS)


class Blocks:
    def __init__(self, checkpoint, root, observer, native, protected):
        self.checkpoint, self.root, self.observer = checkpoint, root, observer
        self.panels = native, protected
        self.model = None
        self.completed = {}
        self.error = 0.0

    def __call__(self, n, index):
        check(
            n in reference.SIZES
            and type(index) is int
            and 0 <= index < 256
            and torch.is_inference_mode_enabled(),
            "wrong CPU replay",
        )
        offset, row = index - index % 2, index % 2
        if (n, offset) not in self.completed:
            if self.model is None:
                self.model = load_cpu(self.checkpoint, self.root)
            docs = causal._batch(self.root, offset, self.panels)[:, -n:]
            seq = torch.tensor(docs.astype("int64"))
            trace = self.observer.traces[offset + reference.SIZES.index(n)]
            a, b = (panel[str(n)][offset : offset + 2] for panel in self.panels)
            args = self.model, self.observer, trace, docs, seq
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                lexical, lexical_copy, e1 = causal._parent(*args, a, "native")
                _, protected_copy, e2 = causal._parent(*args, b, "protected")
            self.error = max(self.error, e1, e2)
            self.completed[n, offset] = (lexical, lexical_copy, protected_copy)
        return [x[row] for x in self.completed[n, offset]]

    def summary(self):
        k = len(self.completed)
        return dict(
            matched_parent_batches=k,
            route_documents=4 * k,
            route_blocks=32 * k,
            document_totals_checked=12 * k,
            max_document_error=self.error,
        )


def _one(a, b, flags, replay, n, i):
    totals = (a["native_nll"], a["mixed_nll"], b["mixed_nll"])
    check(
        all(map(reference._loss, totals))
        and len(flags) == 8
        and all(type(x) is decisions.Choice for x in flags),
        "malformed document",
    )
    choices = list(zip(*(d.codes() for d in flags), strict=True))
    mixed = any(len(set(column)) > 1 for column in choices)
    values = None
    if mixed:
        check(callable(replay), "block sums required")
        values = replay(n, i)
        check(
            type(values) is list
            and len(values) == 3
            and all(
                type(row) is list
                and len(row) == 8
                and all(map(reference._loss, row))
                and abs(math.fsum(row) - v) <= 1e-7
                for row, v in zip(values, totals, strict=True)
            ),
            "different parent totals",
        )

    def total(column):
        if len(set(column)) == 1:
            return totals[column[0]]
        return math.fsum(values[k][block] for block, k in enumerate(column))

    return [total(col) for col in choices], mixed


def _extra(group):
    return dict(
        actions=decisions.counts([x for doc in group for x in doc]),
        documents=len(group),
        documents_additional_local=sum(any(d.local for d in doc) for doc in group),
        documents_additional_singleton=sum(any(d.singleton for d in doc) for doc in group),
    )


def apply(native, protected, flags, replay):
    check(
        set(flags) == set(reference.SIZES) and all(len(v) == 256 for v in flags.values()),
        "different document populations",
    )
    reference._totals(native, protected)
    weights = reference._weights()
    report = {}
    data = []
    for n in reference.SIZES:
        docs = flags[n]
        entries = [
            _one(a, b, row, replay, n, i)
            for i, (a, b, row) in enumerate(
                zip(native[str(n)], protected[str(n)], docs, strict=True)
            )
        ]
        values = np.asarray([x[0] for x in entries], dtype=np.float64)
        data.append(values)
        domains = {}
        for j, name in enumerate(reference.DOMAINS):
            sl = slice(j * 64, (j + 1) * 64)
            domains[name] = dict(**_extra(docs[sl]), **_estimates(values[sl], weights[:, sl]))
        report[str(n)] = dict(
            **_extra(docs),
            full=_estimates(values, weights),
            domains=domains,
            mixed_documents=sum(z[1] for z in entries),
        )
    report["short_minus_full"] = _estimates(data[0] - data[1], weights)
    report["text_component_passed"] = all(
        report[str(n)]["full"]["contrasts"]["singleton_minus_lexical_neural"]["estimate"] <= 0.001
        for n in reference.SIZES
    )
    return report
