"""Pair two registered lexical history diagnostics before resampling."""

import numpy as np

from donor_65.members import require
from source_65 import analysis

CONTEXTS = ("native16", "cued65")
READERS = tuple(f"{arm}_{ctx}" for ctx in CONTEXTS for arm in ("F2", "F1"))
EFFECTS = ("posterior_length", "posterior_swap", "over_fixed", "extra", "posterior_gain")
INTERACTIONS = {
    "length_F2_minus_F1": "posterior_length",
    "gain_F2_minus_F1": "posterior_gain",
    "extra_F2_minus_F1": "extra",
}
LAYOUT = [("en", 16), ("zh", 7), ("math", 16), ("qa", 16)]


def selected(scores):
    """Keep only the predeclared token effects from the full archive replay."""
    require(set(scores) == set(READERS), "changed neural conditions")
    out = {}
    for reader in READERS:
        values = scores[reader]
        require(set(EFFECTS) <= set(values), "missing token effect")
        out[reader] = {k: values[k] for k in EFFECTS}
        for x in out[reader].values():
            require(
                type(x) is np.ndarray
                and x.shape == (110, 256)
                and x.dtype == np.float64
                and np.isfinite(x).all(),
                "incorrect per-target scores",
            )
    return out


def change(early, late):
    """Return 10,882 minus 8,954 in nats per target using a single set of paired draws."""
    a, b = selected(early), selected(late)
    with np.errstate(over="raise", invalid="raise"):
        shifts = {reader: {k: b[reader][k] - a[reader][k] for k in EFFECTS} for reader in READERS}
        for ctx in CONTEXTS:
            f2, f1 = shifts["F2_" + ctx], shifts["F1_" + ctx]
            shifts["paired_" + ctx] = {
                key: f2[metric] - f1[metric] for key, metric in INTERACTIONS.items()
            }
        return analysis.summarize(shifts, LAYOUT, analysis.weights(LAYOUT))
