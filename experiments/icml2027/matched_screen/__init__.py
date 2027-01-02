"""Aggregate the fixed, paired four-arm Relay9 development screen."""

import csv
import io
from collections.abc import Mapping
from itertools import combinations

import numpy as np

from width_trial import _bootstrap, _DRAWS, _SEED

from .report import render

__all__ = ["summarize", "trajectory_csv", "render"]
_ARMS = ("plain", "confidence", "follow", "credit")
_DOMAINS = ("English", "Chinese", "math", "QA")
_FIELDS = ("native", "initial", "final", "assigned", "available", "native_top", "initial_top", "final_top")
_CHANGES = ("initial_vs_final", "native_vs_final", "native_since_start")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _validate(panels):
    _check(isinstance(panels, Mapping) and set(panels) == set(_ARMS), "expected all four arms")
    steps = None
    for arm in _ARMS:
        panel = panels[arm]
        _check(isinstance(panel, Mapping) and len(panel)
               and all(isinstance(s, (int, np.integer)) and not isinstance(s, bool) for s in panel),
               "invalid step keys")
        if steps is None:
            end = int(max(panel))
            _check(256 <= end <= 38400 and end % 256 == 0, "invalid final checkpoint")
            steps = [0, 16, 64, *range(256, end + 1, 256)]
        _check(set(panel) == set(steps), "missing or unaligned checkpoints")
        for x in panel.values():
            _check(isinstance(x, np.ndarray) and x.dtype == np.float64 and x.shape == (64, 8),
                   "expected a (64, 8) float64 matrix")
            _check(np.isfinite(x).all() and (x >= 0).all() and (x[:, 3:] <= 1).all(),
                   "invalid loss or fraction")
            counts = x[:, 4:] * 256
            _check((counts == np.rint(counts)).all(), "nonintegral availability or hit count")
    return steps


def _means(x):
    means = x.mean(axis=0)
    _check(np.isfinite(means).all(), "nonfinite mean")
    return dict(zip(_FIELDS, means.tolist()))


def _changes(x, base):
    # Loss is left minus right, accuracy is right minus left. Native drift is now minus start.
    return ((x[:, 1] - x[:, 2], 100 * (x[:, 7] - x[:, 6])),
            (x[:, 0] - x[:, 2], 100 * (x[:, 7] - x[:, 5])),
            (x[:, 0] - base[:, 0], 100 * (x[:, 5] - base[:, 5])))


def _domain_intervals(docs):
    """Repeat the exact paired draws for pointwise intervals within each domain."""
    rng = np.random.Generator(np.random.PCG64(_SEED))
    estimates = np.empty((_DRAWS, 4, docs.shape[1]))
    for i in range(0, _DRAWS, 200):
        chunk = estimates[i:i+200]
        indices = 4 * rng.integers(16, size=(len(chunk), 4, 16)) + np.arange(4)[None, :, None]
        chunk[:] = docs[indices].mean(axis=2)
    return np.quantile(estimates, [.025, .975], axis=0, method="linear", overwrite_input=True)


def _family(matrix, records, field):
    critical, rows = _bootstrap(matrix, len(records))
    limits = _domain_intervals(matrix)
    for j, (record, row) in enumerate(zip(records, rows, strict=True)):
        row["domain_pointwise"] = {d: limits[:, i, j].tolist() for i, d in enumerate(_DOMAINS)}
        for method in ("pointwise", "simultaneous"):
            lo, hi = row[method]
            row[method + "_includes_zero"] = lo <= 0 <= hi
        record[field] = row
    return dict(size=len(records), critical=critical)


def summarize(panels):
    """Return aggregate-only values for the latest checkpoint shared by all four arms."""
    steps = _validate(panels)
    step = steps[-1]
    latest = {a: panels[a][step] for a in _ARMS}
    arms, domains = {}, {d: {} for d in _DOMAINS}
    changes, pairs = [], []
    within, between = [], []
    for arm, x in latest.items():
        _, stats = _bootstrap(x, 0)
        arms[arm] = _means(x)
        arms[arm]["pointwise"] = {k: s["pointwise"] for k, s in zip(_FIELDS, stats)}
        for i, d in enumerate(_DOMAINS):
            domains[d][arm] = _means(x[i::4])
        for k, vectors in zip(_CHANGES, _changes(x, panels[arm][0])):
            changes.append(dict(arm=arm, contrast=k))
            within.append(vectors)
    for a, b in combinations(_ARMS, 2):
        x, y = latest[a], latest[b]
        pairs.append(dict(left=a, right=b))
        between.append((x[:, 2] - y[:, 2], 100 * (y[:, 7] - x[:, 7])))

    families = {}
    for name, vectors, records in (("corrections", within, changes), ("pairs", between, pairs)):
        for index, key in enumerate(("loss", "accuracy_pp")):
            matrix = np.column_stack([v[index] for v in vectors])
            families[name + "_" + key] = _family(matrix, records, key)
    inference = dict(seed=_SEED, draws=_DRAWS, documents=64, targets_per_document=256,
                     families=families, scope="Exploratory paired development screen. One training "
                     "seed, repeated checkpoints, familiar documents and selection feedback.")
    return dict(step=step, checkpoints=len(steps), arms=arms, domains=domains,
                corrections=changes, pairs=pairs, inference=inference)


def trajectory_csv(panels):
    """Write every shared step and arm as a single aggregate row in CSV text."""
    steps = _validate(panels)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["step", "arm", *_FIELDS,
                     *(f"{k}_{metric}" for k in _CHANGES for metric in ("loss", "accuracy_pp")),
                     *(f"{d}_{k}" for d in _DOMAINS for k in _FIELDS)])
    for step in steps:
        for arm in _ARMS:
            x = panels[arm][step]
            change = _changes(x, panels[arm][0])
            writer.writerow([step, arm, *_means(x).values(),
                             *(float(v.mean()) for pair in change for v in pair),
                             *(v for i in range(4) for v in _means(x[i::4]).values())])
    return out.getvalue()
