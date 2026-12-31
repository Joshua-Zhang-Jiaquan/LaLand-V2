"""Descriptive two-source training contrasts, in nats per target at a single checkpoint."""

from math import fsum, ldexp

import numpy as np


SOURCES = ("A", "B")
COMPARATORS = {"F2_vs_first": "F2_first", "F2_vs_F1": "F1"}
METRICS = ("short", "full", "exchanged", "length", "exchange")
PER_SOURCE = 4 * 256


def _cell(*parts):
    """Sum signed observations together before rounding, preserving tiny contrasts."""
    x = np.concatenate(parts, axis=-1)
    return dict(
        A=fsum(x[:, 0].flat) / PER_SOURCE,
        B=fsum(x[:, 1].flat) / PER_SOURCE,
        mean=fsum(x.flat) / (2 * PER_SOURCE),
    )


def _row(native, other=None):
    s, f, e = np.moveaxis(native, 2, 0)
    if other is None:
        return dict(
            short=_cell(s),
            full=_cell(f),
            exchanged=_cell(e),
            length=_cell(s, -f),
            exchange=_cell(e, -f),
        )
    a, b, c = np.moveaxis(other, 2, 0)
    # Use native F2 minus comparator for context gains and the reverse for losses.
    return dict(
        short=_cell(a, -s),
        full=_cell(b, -f),
        exchanged=_cell(c, -e),
        length=_cell(s, -f, -a, b),
        exchange=_cell(e, -f, -c, b),
    )


def _verify(raw, scores):
    """Group by source first. Integer units of 2**-149 cover every finite FP32 loss."""
    grouped = {}
    for name, x in raw.items():
        scaled = np.ldexp(x.astype(np.float64), 149)
        a, b = [[sum(map(int, scaled[:, i, j].flat)) for j in range(3)] for i in range(2)]
        grouped[name] = dict(A=a, B=b, mean=[m + n for m, n in zip(a, b, strict=True)])
    for source in (*SOURCES, "mean"):
        count = PER_SOURCE * (2 if source == "mean" else 1)
        totals = {name: v[source] for name, v in grouped.items()}
        for key, ref in COMPARATORS.items():
            totals[key] = [a - b for a, b in zip(totals[ref], totals["F2"], strict=True)]
        for key, (short, full, exchanged) in totals.items():
            if key in COMPARATORS:
                length, exchange = full - short, full - exchanged
            else:
                length, exchange = short - full, exchanged - full
            for k, n in zip(METRICS, (short, full, exchanged, length, exchange), strict=True):
                if scores[key][k][source] != ldexp(n, -149) / count:
                    raise ValueError("source totals and paired contrasts disagree")


def _signs(row, comparison):
    keys = ("length", "exchange", "full") if comparison else ("length", "exchange")
    signs = {k: {s: (x > 0) - (x < 0) for s, x in row[k].items()} for k in keys}
    both = {s: signs["length"][s] == signs["exchange"][s] == 1 for s in SOURCES}
    return dict(**signs, both_positive=both, both_on_each=all(both.values()))


def summarize(losses):
    """Use F1 and F2 FP32 NLL arrays in authenticated packet order.

    Axes are offset (0,2,5,8), parent (A,B), history (short,full,exchanged),
    reader (native, then first-only for F2), pointer (on,off) and 256 labels.
    The caller authenticates those axes, the checkpoint and common target IDs.

    Length is short minus full and exchange is exchanged minus full. In each
    comparison the history fields give comparator loss minus F2 loss. The two
    interactions subtract comparator context gains from F2 context gains.
    In scores[pointer][reader][metric], A and B are the two parent means.
    The pooled mean gives each parent half weight. In signs[pointer][reader],
    both_on_each requires positive length and exchange on each parent. Signs
    use the signed sums directly. Zero is a tie. The exchange is cross-domain,
    and the four overlapping histories per source are descriptive only.
    """
    if not isinstance(losses, dict) or set(losses) != {"F1", "F2"}:
        raise ValueError("expected exactly F1 and F2")
    for arm, n in (("F1", 1), ("F2", 2)):
        x = losses[arm]
        if (
            not isinstance(x, np.ndarray)
            or np.ma.isMaskedArray(x)
            or x.shape != (4, 2, 3, n, 2, 256)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError("expected finite nonnegative FP32 training NLLs")
    scores, signs = {}, {}
    for i, pointer in enumerate(("on", "off")):
        raw = dict(
            F1=losses["F1"][:, :, :, 0, i, :],
            F2=losses["F2"][:, :, :, 0, i, :],
            F2_first=losses["F2"][:, :, :, 1, i, :],
        )
        rows = {name: _row(x) for name, x in raw.items()}
        rows.update({key: _row(raw["F2"], raw[ref]) for key, ref in COMPARATORS.items()})
        _verify(raw, rows)
        scores[pointer] = rows
        signs[pointer] = {k: _signs(row, k in COMPARATORS) for k, row in rows.items()}
    return dict(
        parents=2,
        windows_per_parent=4,
        targets_per_parent=PER_SOURCE,
        targets=2 * PER_SOURCE,
        split="training",
        cross_domain=True,
        eligible_for_selection=False,
        scores=scores,
        signs=signs,
    )
