"""Compare recorded FP64 losses with conservative rounding of probabilities above one."""

import math

import numpy as np

from . import VIEWS, _family, decisions, summarize, validate
from .mass import audit


def recorded(loss, hit, mass_error):
    """Return the raw report and a sensitivity analysis, without changing input arrays.

    Entries for each mode and document in mass_error bound all nine measured laws.
    This function requires authenticated errors computed from the full distributions.
    Clipping by itself can hide a faulty model, so the measured error check comes first.
    """
    from width_trial import _keys, _matrix, _means

    _keys(loss, VIEWS)
    _keys(hit, VIEWS)
    for k in VIEWS:
        x = loss[k]
        if type(x) is not np.ndarray or x.dtype != np.float64 or x.shape != (64, 256):
            raise ValueError("expected a raw FP64 loss matrix")
        _matrix(hit[k], np.bool_)
    audit_result = audit(np.stack([loss[k] for k in VIEWS]), mass_error)
    clipped = summarize({k: np.maximum(loss[k], 0.) for k in VIEWS}, hit)
    # Only NLLs can change. Recompute both domain means and joint bands with the
    # original arithmetic. Preserve the original paired greedy family verbatim.
    levels = [dict(row, loss=_means(loss[k].mean(axis=1)))
              for row, k in zip(clipped["levels"], VIEWS, strict=True)]
    nll = _family("loss", loss)
    result = dict(levels=levels, loss=nll, hit=clipped["hit"], checks=decisions(nll["effects"]))
    validate(result)
    for left, right, meta in zip(nll["effects"], clipped["loss"]["effects"],
                                 audit_result["contrasts"], strict=True):
        if (left["contrast"] != right["contrast"] or left["contrast"] != meta["contrast"]
                or not math.isclose(left["mean"], meta["raw_mean"], abs_tol=1e-13, rel_tol=0.)
                or not math.isclose(right["mean"], meta["clamped_mean"], abs_tol=1e-13, rel_tol=0.)):
            raise ValueError("independent contrast mismatch")
    sensitivity = dict(audit=audit_result, clipped_loss=clipped["loss"],
                       clipped_checks=clipped["checks"], agreement=result["checks"] == clipped["checks"])
    return result, sensitivity
