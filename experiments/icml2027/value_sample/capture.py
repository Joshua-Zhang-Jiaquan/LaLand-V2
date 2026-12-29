"""Non-mutating observations of the actual lexical and shared-bank paths."""

from types import SimpleNamespace

import torch
from architecture import memory, network
from confirmation_training.binding import bind
from shared_reader.route import Core
from .measure import inspect, require


class ObservedCore(Core):
    report = None

    def _partition(self, scan, pos, chosen, keys, values, mode, disable_sparse):
        bank = super()._partition(scan, pos, chosen, keys, values, mode, disable_sparse)
        require(self.report is None and self.mode == "suffix", "unexpected extra read")
        self.report = inspect(pos, chosen, keys.dense(), values.dense(), scan.old, bank)
        return bank


def suffix(model, x, route):
    require(x.ndim == 2 and len(x[0]) >= 320 and x.shape[1] % 32 == 0, "unaligned input")
    reader = ObservedCore(model, route, len(x))
    past = reader.commit(x[:, :-256])
    blocks = x[:, -256:].reshape(len(x), 8, 32)
    rot = model.rotation(blocks, x.size(1) - 256)
    _, _, selected, _, _ = reader.prepare(blocks, rot, False, False, past)
    require(reader.report is not None and reader.selected is selected, "no observation")
    return reader.report, selected


def packed(model, x):
    require(
        x.ndim == 2 and len(x) == 1 and x.size(1) % 32 == 0 and x.size(1) >= 320,
        "one aligned packed row",
    )
    reports = []

    def observe(scan, pos, chosen, keys, values, mode, disable_sparse):
        require(not reports and mode == "surviving" and not disable_sparse, "unexpected correction")
        bank = memory.partition(scan, pos, chosen, keys, values, mode, disable_sparse)
        reports.append(inspect(pos, chosen, keys.dense(), values.dense(), scan.old, bank))
        return bank

    call = bind(network.Model.prepare, memory=SimpleNamespace(partition=observe))
    blocks = x.reshape(1, -1, 32)
    _, _, chosen, _, _ = call(model, blocks, model.rotation(blocks, 0), False, False)
    require(len(reports) == 1, "missing packed observation")
    return reports[0], chosen


def compare(model, x, groups):
    """One ordinary two-document batch. Preserve the real CPU batch conventions."""
    require(len(x) == 2 and not model.training and not torch.is_grad_enabled(), "frozen pair")
    last = []
    for row in x.split(1):
        observed, chosen = packed(model, row)
        groups["packed"].merge(observed)
        last.append(chosen[:, -8:])
    native, lex = suffix(model, x, "native")
    protected, other = suffix(model, x, "protected")
    groups["native"].merge(native)
    groups["protected"].merge(protected)
    return dict(
        suffix_queries=int(lex.shape[0] * lex.shape[1]),
        lexical_disagreements=int((torch.cat(last) != lex).any(-1).sum()),
        first_page_changes=int((lex[..., 0] != other[..., 0]).sum()),
        companion_changes=int((lex[..., 1] != other[..., 1]).sum()),
    )
