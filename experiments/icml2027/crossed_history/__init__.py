"""Reduce aligned development forecasts to paired document and occurrence-group statistics."""

import numpy as np

from history_profile import GROUPS, _effect
from width_trial import _check, _DOMAINS, _keys, _matrix, _means, _positive, _reduce

from .report import render

__all__ = ["summarize", "render", "PATHS", "PAIRS"]

PATHS = ("N4", "C4", "C4_16", "L4", "S4", "R4", "A4",
         "N16", "C16", "L16", "S16", "R16", "A16", "LX", "SX",
         "RL", "AL", "RA", "AA", "RP", "AP")
PAIRS = (("L4", "LX"), ("S4", "SX"), ("R4", "RL"), ("A4", "AL"),
         ("RL", "RA"), ("AL", "AA"), ("RP", "RA"), ("AP", "AA"),
         ("RL", "R16"), ("RA", "R16"), ("C4_16", "RL"), ("SX", "RL"))


def _complete(x, dtype):
    _check(not np.ma.isMaskedArray(x), "incomplete panel")
    return _matrix(x, dtype)


def _level(path, loss, hit):
    doc = loss.mean(axis=1)
    _check(np.isfinite(doc).all(), "nonfinite document loss")
    return dict(path=path, correct=int(hit.sum()), **_means(doc),
                by_domain={d: int(hit[i::4].sum()) for i, d in enumerate(_DOMAINS)})


def _counts(rows, doc):
    groups = {}
    for name in GROUPS:
        g = rows["groups"][name]
        groups[name] = dict(targets=g["targets"], gain=g["gain"], contribution=g["contribution"],
                            fixed=g["better"], broken=g["worse"])
    return dict(wins=int((doc > 0).sum()), ties=int((doc == 0).sum()),
                losses=int((doc < 0).sum()), fixed=rows["better"], broken=rows["worse"],
                groups=groups)


def _paired(left, right, loss, hit, membership):
    doc = (loss[left] - loss[right]).mean(axis=1)
    # The existing history reducer checks the four contributions and the hit
    # changes independently, using the domain's own denominator in each slice.
    raw = _effect(left, right, loss, hit, membership)
    counts = _counts(raw, doc)
    _check(counts["fixed"] - counts["broken"] == int(hit[right].sum()) - int(hit[left].sum()),
           "top-one counts disagree")
    by_domain = {d: _counts(raw["domains"][d], doc[i::4]) for i, d in enumerate(_DOMAINS)}
    return dict(left=left, right=right, by_domain=by_domain, **counts), doc


def _checks(effects):
    def material(index):
        row = effects[index]
        return _positive(row) and row["mean"] >= .01

    full = effects[8]
    return dict(local_history=material(2),
                retains_full=not full["descriptive"] and full["simultaneous"][1] < .05,
                archive=material(4),
                alignment=_positive(effects[4]) and _positive(effects[6]),
                beyond_lexical=material(11))


def summarize(loss, hit, membership):
    """Return aggregate-only results for 64 rotating-domain histories of 256 targets each.

    Derive membership from the aligned 16K IDs with history_profile.bucket after
    scoring all 21 paths. The caller verifies the alignment and provenance.
    """
    _keys(loss, PATHS)
    _keys(hit, PATHS)
    loss = {k: _complete(loss[k], np.float64) for k in PATHS}
    hit = {k: _complete(hit[k], np.bool_) for k in PATHS}
    membership = _complete(membership, np.uint8)
    _check(membership.max() < len(GROUPS), "invalid occurrence category")

    levels = [_level(p, loss[p], hit[p]) for p in PATHS]
    contrasts = [_paired(a, b, loss, hit, membership) for a, b in PAIRS]
    out = _reduce(levels, contrasts)
    out["checks"] = _checks(out["effects"])
    return out
