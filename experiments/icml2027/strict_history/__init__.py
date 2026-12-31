"""Admit longer history only when it strictly extends the best buffered match."""

from dataclasses import dataclass

import dual_history as dual
from suffix_cache.engine import check, winners

__all__ = ["select", "Prediction", "State", "Reader"]


def _length(row):
    best = winners(row)
    return best[0][2] if best else 0


def select(row, start):
    """Return an ordered posting tuple in full coordinates and its admission flag.

    The input is a single full-prefix lookup, newest successor first. Restrict
    the match itself as well as the four-token key when forming the control.
    """
    check(
        type(row) is tuple
        and len(row) <= 4
        and all(
            type(item) is tuple and len(item) == 3 and all(type(x) is int for x in item)
            for item in row
        ),
        "expected at most four integer postings",
    )
    narrow = dual.crop(row, start)
    if _length(row) > max(4, _length(narrow)):
        return row, True
    return tuple((p + start, y, n) for p, y, n in narrow), False


@dataclass(frozen=True)
class Prediction(dual.Prediction):
    """Keep both child posteriors live even when their current postings agree."""

    admits: bool

    def observe(self, token, base):
        state, dynamic, static = super().observe(token, base)
        return State(state.buffered, state.full), dynamic, static


@dataclass(frozen=True)
class State(dual.State):
    """Two causal evidence scalars for the buffered and filtered experts."""

    def predict(self, row, start):
        picked, admits = select(row, start)
        p = super().predict(picked, start)
        return Prediction(p.dynamic, p.static, p.prior, p.components, admits)


class Reader(dual.Reader):
    """Use the existing single lookup and predict-before-observe lifecycle."""

    def __init__(self, prefix, start, targets):
        super().__init__(prefix, start, targets)
        self.state = State()
