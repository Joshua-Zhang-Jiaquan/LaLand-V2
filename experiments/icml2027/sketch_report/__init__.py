"""Aggregate the seven registered loss comparisons for the bounded address experiment."""

from collections.abc import Mapping

import numpy as np

from width_trial import _bootstrap, _DOMAINS, _DRAWS, _SEED

from .report import _ARMS, _READERS, render

__all__ = ["summarize", "render"]
_CONTRASTS = (("native", "R"), ("calibrated", "R"), ("L", "S"), ("S", "F"),
              ("S", "R"), ("F", "R"), ("R", "contextual"))


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _keys(values, names):
    _check(isinstance(values, Mapping) and set(values) == set(names),
           f"expected exactly {', '.join(names)}")


def _panel(values, names, dtype):
    _keys(values, names)
    out = {}
    for name in names:
        arr = values[name]
        _check(isinstance(arr, np.ndarray) and not np.ma.isMaskedArray(arr)
               and arr.dtype == dtype and arr.shape == (64, 256),
               f"expected a complete (64, 256) {np.dtype(dtype)} matrix for {name}")
        arr = np.asarray(arr)
        if dtype == np.float64:
            _check(np.isfinite(arr).all() and (arr >= 0).all(), "invalid negative log likelihood")
        out[name] = arr
    return out


def _masks(flags):
    _keys(flags, _ARMS)
    masks = {a: _panel(flags[a], ("repeated", "reserved", "offered"), np.bool_) for a in _ARMS}
    for mask in masks.values():
        for name in ("repeated", "reserved"):
            _check(np.array_equal(mask[name], masks["L"][name]), f"inconsistent {name} flags")
        _check(not (mask["reserved"] & mask["offered"]).any(), "reserved target marked offered")
    return masks


def _record(nll, hits, native, selected):
    size = int(selected.sum())
    wins = int(np.count_nonzero(selected & hits & ~native))
    regressions = int(np.count_nonzero(selected & ~hits & native))
    correct = int(np.count_nonzero(selected & hits))
    mean = float(nll[selected].mean()) if size else None
    _check(mean is None or np.isfinite(mean), "nonfinite group mean")
    return dict(targets=size, nll=mean, hits=correct, hit_rate=correct / size if size else None,
                wins=wins, regressions=regressions,
                hit_change_pp=100 * (wins - regressions) / size if size else None)


def _descriptive(loss, hit, reader, selected):
    values = (loss[reader], hit[reader], hit["native"], selected)
    row = _record(*values)
    row["domains"] = {d: _record(*(x[i::4] for x in values)) for i, d in enumerate(_DOMAINS)}
    return row


def _checks(effects):
    def gain(contrast, threshold):
        e = effects[contrast]
        return not e["descriptive"] and e["mean"] >= threshold and e["simultaneous"][0] > 0.

    gap = effects["R", "contextual"]
    return dict(feedback=gain(("F", "R"), .002), calibrated=gain(("calibrated", "R"), .01),
                retention=not gap["descriptive"] and gap["simultaneous"][1] < .05)


def summarize(loss, hit, flags):
    """Return JSON-compatible aggregate scores on the 64 aligned, rotating-domain documents."""
    loss = _panel(loss, _READERS, np.float64)
    hit = _panel(hit, _READERS, np.bool_)
    masks = _masks(flags)
    docs = np.column_stack([(loss[a] - loss[b]).mean(axis=1) for a, b in _CONTRASTS])
    critical, rows = _bootstrap(docs, len(_CONTRASTS))
    effects = dict(zip(_CONTRASTS, rows, strict=True))
    for (a, b), row in effects.items():
        row.update(left=a, right=b)

    all_positions = np.ones((64, 256), np.bool_)
    readers = {a: _descriptive(loss, hit, a, all_positions) for a in _READERS}
    diagnostics = {}
    for a, mask in masks.items():
        groups = dict(repeated=mask["repeated"], reserved=mask["reserved"], unsupported=~mask["offered"])
        diagnostics[a] = {name: _descriptive(loss, hit, a, group) for name, group in groups.items()}

    return dict(documents=64, targets=64 * 256, draws=_DRAWS, seed=_SEED, critical=critical,
                readers=readers, diagnostics=diagnostics, effects=rows, checks=_checks(effects))
