"""Test a case in which conditional prediction for first occurrences cannot change."""

import numpy as np

from sketch_trial.addresses import labels
from sketch_trial.projection import require
from history_profile import bucket
from .conditional import partition


def check(words, trace, missing, prepared, predictions, reference):
    """Compare the same T parameters with altered reads, keeping the original O list."""
    b = prepared.proposal.batch
    split = partition(words, trace, b, missing)
    ref = reference.items[16].batch
    for field in ("ptr", "words", "logp", "X"):
        require(np.array_equal(getattr(b, field), getattr(ref, field)), "different S candidates")
    for field in ("listed", "residual", "logz", "delta", "pred"):
        require(np.array_equal(getattr(reference.laws[16, "O"], field), getattr(prepared.base, field)),
                "different O forecast")
    for key in ("T", "K", "P"):
        require(not prepared.signals[key][split.new].any(), "memory reached an unseen word")
    first = bucket(words) == 3
    y, lp = labels(words, trace)
    observed, normal, delta = {}, {}, {}
    for key in ("T", "A", "P"):
        f = predictions[key]
        require(f._batch is b, "different prediction list")
        score = f.observe(y, lp)
        require(not score.clipped.any(), "clipped target")
        groups, _ = split.observe(f, first, score.nll)
        observed[key] = (score.nll - groups)[first]
        normal[key] = (score.nll - f.logz)[first]
        delta[key] = f.delta[split.new]
    worst = 0.
    for values in (observed, normal, delta):
        for key in ("A", "P"):
            error = float(np.max(abs(values["T"] - values[key]), initial=0.))
            require(error <= 2.e-12, "conditional control changed")
            worst = max(worst, error)
    return dict(targets=int(first.sum()), entries=int(split.new.sum()), error=worst)
