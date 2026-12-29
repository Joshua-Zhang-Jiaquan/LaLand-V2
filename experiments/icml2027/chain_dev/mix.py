"""Fixed half-strength raw-ID mixture. No archive writes or learned checkpoint changes."""

from typing import NamedTuple
import numpy as np
import torch

from data import check
from bridge_probe.conditional import ConditionalIndex
from chain_pointer.reader import Pair
from chain_pointer import receipts
from chain_transfer import audit, selector, training

BETA = .5
N = 16
BLOCK = 32
ACTIVE = 4


def collect(items):
    return Pair(*(torch.as_tensor(np.stack(b)) for b in zip(*items, strict=True)))


def route(prefix, index, previous=0):
    """Append only newly committed tokens. First page is stable under protection."""
    check(previous == index.size * N and previous < len(prefix), "incremental input")
    selection = index.extend(prefix[previous:]).compare_routes()
    check(selection.lexical[0] == selection.protected[0], "unstable first slot")
    return training.take(prefix, selection.protected), selection.lexical


def language_pairs(document):
    check(document.ndim == 1 and len(document) in (4096, 16384), "development extent")
    previous = 0
    index = ConditionalIndex()
    pairs, lexical = [], []
    for cut in range(len(document) - 256, len(document), BLOCK):
        item, native = route(document[:cut], index, previous)
        pairs.append(item)
        lexical.append(native)
        previous = cut
    return pairs, lexical


class Mass(NamedTuple):
    ids: torch.Tensor
    value: torch.Tensor

    def total(self):
        return self.value.sum(-1)

    def matched(self, gold):
        check(gold.shape == self.value.shape[:-1] and (gold >= 0).all(), "invalid gold")
        return (self.value * (gold[..., None] == self.ids[:, None])).sum(-1)

    def nll_delta(self, gold, nll):
        """Log-domain difference for slots where the posterior has address mass."""
        check(nll.shape == gold.shape and torch.isfinite(nll).all(), "invalid reference")
        return -torch.logaddexp(torch.log1p(-BETA * self.total()),
                                (BETA * self.matched(gold)).log() + nll.double())


class Frozen:
    def __init__(self, selector_path):
        self.coef = torch.from_numpy(audit.read_weights(selector_path))
        self.reader = receipts.synthetic_reader()

    @torch.inference_mode()
    def address(self, items):
        with torch.autocast("cpu", enabled=False):
            pair = collect(items)
            chosen, use = selector.apply(pair, self.coef)
            prediction = self.reader(chosen)
            check(not prediction.address[:, ACTIVE:].count_nonzero(), "unregistered filters")
            ids = chosen.tokens.flatten(1)
            weights = prediction.address[:, :ACTIVE].double()
            check(weights.isfinite().all() and (weights >= 0).all()
                  and not weights.masked_select(ids[:, None, :] < 0).count_nonzero(),
                  "invalid address mass")
            total = weights.sum(-1, keepdim=True)
            check(total.max() <= 1.000002, "overflow in pointer mass")
            # Remove at most FP32 roundoff. Keep the learned abstention probability.
            mass = Mass(ids, weights / total.clamp_min(1.))
            return mass, prediction.top(chosen)[:, :ACTIVE], use
