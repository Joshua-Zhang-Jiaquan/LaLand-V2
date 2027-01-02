"""Pair short neural histories with longer lexical corrections on accepted prefixes."""

import numpy as np

from crossed_history import _complete, _level, _paired
from history_profile import GROUPS
from width_trial import _check, _DOMAINS, _keys, _reduce

from .report import PAIRS, PATHS, _checks, render, validate

__all__ = ["summarize", "render", "validate", "PATHS", "PAIRS"]


def _documents(values):
    return dict(wins=int((values > 0).sum()), ties=int((values == 0).sum()),
                losses=int((values < 0).sum()))


def _extra(values, **label):
    label.update(_documents(values))
    label["by_domain"] = {name: _documents(values[j::4]) for j, name in enumerate(_DOMAINS)}
    return label, values


def summarize(loss, hit, membership):
    """Reduce only complete, aligned 64 by 256 panels in rotating domain order.

    The caller supplies FP64 losses, Boolean top-one hits and the uint8 labels
    returned by history_profile.bucket on each full history after prediction.
    The reducer does not authenticate the source forecasts.
    """
    _keys(loss, PATHS)
    _keys(hit, PATHS)
    x = {k: _complete(loss[k], np.float64) for k in PATHS}
    h = {k: _complete(hit[k], np.bool_) for k in PATHS}
    labels = _complete(membership, np.uint8)
    _check(GROUPS == ("inside", "boundary", "far", "unseen") and labels.max() < 4,
           "unexpected occurrence grouping")

    levels = [_level(k, x[k], h[k]) for k in PATHS]
    items = [_paired(a, b, x, h, labels) for a, b in PAIRS]
    gain = x["LR"] - x["GR"]
    for j in (2, 3):
        # Keep all 256 positions, including zero contributions in empty histories.
        docs = np.where(labels == j, gain, 0.).mean(axis=1)
        items.append(_extra(docs, left="LR", right="GR", group=GROUPS[j]))
    items.append(_extra(items[3][1] - items[2][1], left="LR − GR", right="LF − GF"))
    summary = _reduce(levels, items)
    summary["checks"] = _checks(summary["effects"])
    validate(summary)
    return summary
