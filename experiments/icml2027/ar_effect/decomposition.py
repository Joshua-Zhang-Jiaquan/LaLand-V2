"""Paired S30 interventions and the independently trained S29 text baseline."""

import numpy as np

from loop_effect import statistics as s


NAMES = (
    "s29",
    "two_minus_s29",
    "two_minus_one",
    "one_minus_project",
    "project_minus_bypass",
    "bypass_minus_s29",
)


def _cell(cell, reference):
    loss, first, _ = s._cell(cell)
    s._keys(reference, ("loss", "first"))
    baseline = np.array([s._number(reference[k]) for k in ("loss", "first")])
    s._need(0 < baseline[0] and baseline[1] <= baseline[0], "invalid S29 blocked loss totals")
    bypass, project, one, two = np.asarray([loss, first]).T
    # Keep the native S30 and S29 scores separate from the four document contrasts.
    columns = (baseline, two, two - one, one - project, project - bypass, bypass - baseline)
    return np.stack(columns, axis=-1) / np.array([[256], [8]])


def _check(values):
    direct = values[..., 1] - values[..., 0]
    reconstructed = values[..., 2:].sum(axis=-1)
    s._need(
        np.isfinite(values).all()
        and np.isfinite(reconstructed).all()
        and np.allclose(direct, reconstructed, rtol=1e-12, atol=1e-12),
        "S30 minus S29 decomposition mismatch",
    )


def _summary(samples, documents):
    means = samples / documents
    _check(means)
    means[..., 1] -= means[..., 0]
    return dict(
        documents=documents,
        tokens=documents * 256,
        loss=s._estimates(NAMES, means[:, 0]),
        first=s._estimates(NAMES, means[:, 1]),
    )


def analyze(rows, reference):
    """Summarize ordered document pairs after the caller verifies source and suffix identity."""
    s._count(rows, 256)
    s._count(reference, 256)
    cells = []
    for i, (a, b) in enumerate(zip(rows, reference, strict=True)):
        for row in (a, b):
            s._keys(row, ("domain", "index", *s.LENGTHS))
            s._identity(row, s.DOMAINS[i // 64], i % 64)
        cells.append([_cell(a[cap], b[cap]) for cap in s.LENGTHS])

    raw = np.asarray(cells).reshape(4, 64, 2, 2, len(NAMES))
    paired = np.concatenate([raw, raw[:, :, :1] - raw[:, :, 1:]], axis=2)
    _check(paired)
    # One stream of whole-document multiplicities for both models, lengths and metrics.
    samples = s._samples(paired)

    def length(j):
        return dict(
            overall=_summary(samples[:, :, j].sum(axis=0), 256),
            domains={d: _summary(samples[i, :, j], 64) for i, d in enumerate(s.DOMAINS)},
        )

    return dict(
        seed=s.SEED,
        draws=s.DRAWS,
        lengths={name: length(j) for j, name in enumerate(s.LENGTHS)},
        short_minus_full=length(2),
    )
