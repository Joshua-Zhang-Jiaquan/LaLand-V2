"""Separate total first-mention mass from choice among new IDs on frozen F2 lists."""

from dataclasses import dataclass

import numpy as np

from history_profile import bucket
from sketch_intervention import crop
from sketch_prefix import inputs
from sketch_trial.features import propose
from sketch_trial.projection import require
from sketch_trial.addresses import labels, N

from .conditional import partition
from .pool import forecasts
from .report import PATHS, WIDTHS


@dataclass(frozen=True)
class Panel:
    items: dict
    laws: dict
    splits: dict
    fingerprint: str

    def observe(self, words, trace):
        require(str(trace["fingerprint"]) == self.fingerprint, "changed history")
        y, lp = labels(words, trace)
        first = bucket(words) == 3
        loss, hit, group, radius = {}, {}, {}, {}
        for key, forecast in self.laws.items():
            scores = forecast.observe(y, lp)
            require(not scores.clipped.any() and scores.hit is not None, "invalid observed loss")
            loss[key], hit[key] = scores.nll, scores.hit
            group[key], radius[key] = self.splits[key[0]].observe(forecast, first, scores.nll)
        return loss, hit, group, first, radius


def build(words, states, trace, missing, transform, theta, once, fixed, update):
    """Forecast before observing targets. Local means cropped external evidence only."""
    x, states, base = inputs(words, states, trace)
    require(len(x) == 16384, "need the original neural trace")
    short, local = crop(x, dict(base, y=None, target=None))
    del local["y"], local["target"]
    items, laws, splits = {}, {}, {}
    codes, _ = transform.apply(states, suffix=N)
    for width in WIDTHS:
        history, src = (short, local) if width == 4 else (x, base)
        require(len(history) == width * 1024, "incorrect external history")
        item = propose(history, codes[-len(history):], src, transform.frequency, "S")
        require(item.postings.max() <= 64, "different posting budget")
        items[width] = item
        fs = forecasts(item.batch, theta, once, fixed, update)
        require(tuple(fs) == PATHS, "missing arm")
        laws.update({(width, k): f for k, f in fs.items()})
    # Both widths must leave exactly the same never-seen alternatives individually listed.
    for width in WIDTHS:
        splits[width] = partition(x, base, items[width].batch, missing)
    for field in ("_row", "words", "logp"):
        new = [getattr(s.batch, field)[s.new] for s in splits.values()]
        require(np.array_equal(*new), "new top-list words or scores changed")
    return Panel(items, laws, splits, str(base["fingerprint"]))


def invariant(full, changed, pivot):
    """Check through the pivot, before accepting the changed ID."""
    require(type(pivot) is int and 0 <= pivot < N, "wrong cutoff")
    stop = pivot + 1
    largest = 0.
    for width in WIDTHS:
        first, second = full.splits[width], changed.splits[width]
        left, right = first.batch, second.batch
        end = int(left.ptr[stop])
        require(np.array_equal(left.ptr[:stop+1], right.ptr[:stop+1]), "list boundaries changed")
        for field in ("words", "logp", "X"):
            require(np.array_equal(getattr(left, field)[:end], getattr(right, field)[:end]),
                    "prefix features changed")
        require(np.array_equal(first.new[:end], second.new[:end]), "different first-mention list")
        for field in ("tail", "lower", "upper"):
            require(np.array_equal(getattr(first, field)[:stop], getattr(second, field)[:stop]),
                    "prefix tail mass changed")
        for name in PATHS:
            a, b = full.laws[width, name], changed.laws[width, name]
            require(np.array_equal(a.pred[:stop], b.pred[:stop]), "winner changed")
            for field in ("delta", "listed", "logz", "residual"):
                n = end if field in ("delta", "listed") else stop
                gap = float(np.max(abs(getattr(a, field)[:n] - getattr(b, field)[:n])))
                require(gap <= 2.e-12, "predictive distribution changed")
                largest = max(gap, largest)
    return largest
