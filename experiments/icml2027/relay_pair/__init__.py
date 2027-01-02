"""Paired document-level comparisons of four trained readers and three frozen references."""

from collections.abc import Mapping

import numpy as np

from width_trial import _bootstrap, _DOMAINS, _DRAWS, _SEED

from .report import render

__all__ = ["summarize", "render"]
_ARMS = ("plain", "confidence", "follow", "credit")
_REFERENCES = ("contextual", "context_alternative", "calibrated")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _readers(values, names, trained):
    _check(isinstance(values, Mapping) and set(values) == set(names),
           f"expected exactly {', '.join(names)}")
    width = 8 if trained else 2
    result = {}
    for name in names:
        x = values[name]
        _check(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x) and
               x.shape == (64, width) and x.dtype == np.float64,
               f"expected a complete (64, {width}) float64 matrix for {name}")
        x = np.asarray(x)
        _check(np.isfinite(x).all() and (x >= 0).all(), f"invalid loss or fraction for {name}")
        fractions = x[:, 3:] if trained else x[:, 1:]
        _check((fractions <= 1).all(), f"invalid probability for {name}")
        counts = 256 * (fractions[:, 1:] if trained else fractions)
        _check((counts == np.rint(counts)).all(), f"nonintegral target count for {name}")
        result[name] = x[:, (2, 7)] if trained else x
    return result


def _levels(x):
    loss = float(x[:, 0].mean())
    _check(np.isfinite(loss), "invalid mean loss")
    return dict(nll=loss, hits=int(256 * x[:, 1].sum()), hit_rate=float(x[:, 1].mean()))


def _signs(v):
    return dict(positive=int((v > 0).sum()), zero=int((v == 0).sum()), negative=int((v < 0).sum()))


def _family(records, docs, key):
    critical, stats = _bootstrap(docs, len(records))
    for record, v, row in zip(records, docs.T, stats, strict=True):
        row["signs"] = _signs(v)
        row["domain_signs"] = {d: _signs(v[i::4]) for i, d in enumerate(_DOMAINS)}
        for method in ("pointwise", "simultaneous"):
            lo, hi = row[method]
            row[method + "_includes_zero"] = lo <= 0 <= hi
        record[key] = row
    return dict(size=len(records), critical=critical)


def summarize(step, panels, references):
    """Return aggregate-only statistics for one common step, preserving all twelve pairs."""
    _check(isinstance(step, (int, np.integer)) and not isinstance(step, bool)
           and 2048 <= step <= 25344 and step % 256 == 0, "invalid common step")
    trained = _readers(panels, _ARMS, True)
    frozen = _readers(references, _REFERENCES, False)
    readers = {}
    for name, x in {**trained, **frozen}.items():
        readers[name] = _levels(x)
        readers[name]["domains"] = {d: _levels(x[i::4]) for i, d in enumerate(_DOMAINS)}

    pairs, losses, accuracy = [], [], []
    for arm, final in trained.items():
        for reference, ref in frozen.items():
            pairs.append(dict(arm=arm, reference=reference))
            losses.append(ref[:, 0] - final[:, 0])
            accuracy.append(100 * (final[:, 1] - ref[:, 1]))

    # Each call replays the same PCG64 indices. Maxima are separate by metric.
    families = dict(loss=_family(pairs, np.column_stack(losses), "loss"),
                    accuracy_pp=_family(pairs, np.column_stack(accuracy), "accuracy_pp"))
    return dict(step=int(step), documents=64, targets=64 * 256, draws=_DRAWS, seed=_SEED,
                readers=readers, families=families, pairs=pairs)
