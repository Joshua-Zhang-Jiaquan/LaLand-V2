"""Reduce matched archive comparisons on the familiar 64-history panel."""

import numpy as np

from crossed_history import _complete, _level, _paired
from history_profile import GROUPS
from width_trial import _check, _keys, _reduce

from .report import PAIRS, PATHS, _checks, render, validate

__all__ = ["PATHS", "PAIRS", "summarize", "validate", "render"]


def summarize(loss, hit, membership):
    """Accept 64 by 256 FP64 NLLs, Boolean hits and uint8 occurrence categories.

    Histories rotate English, Chinese, math and QA. Authenticate matching
    prefixes and targets before reduction. Supply history_profile.bucket labels
    from the full histories only after all paths have completed prediction.
    """
    _keys(loss, PATHS)
    _keys(hit, PATHS)
    x = {k: _complete(loss[k], np.float64) for k in PATHS}
    h = {k: _complete(hit[k], np.bool_) for k in PATHS}
    groups = _complete(membership, np.uint8)
    _check(groups.max() < len(GROUPS), "invalid occurrence category")
    levels = [_level(k, x[k], h[k]) for k in PATHS]
    effects = [_paired(a, b, x, h, groups) for a, b in PAIRS]
    result = _reduce(levels, effects)
    result["checks"] = _checks(result["effects"])
    return validate(result)
